**Claude:** I wrote this whole file on 2026-11-30 and used it to label every message in `messages.jsonl`. None of it is David's text yet. It expands the draft rubric in [PLAN.md](../PLAN.md).\

# Router labelling rubric (v1)

**The one rule:** label each first message with the **cheapest tier that would very likely do the task well** in a coding agent (Claude Code, Codex, OpenCode), assuming the agent can read the repo.

## Tiers

| Tier | Example model | What belongs here |
|---|---|---|
| 1 | Haiku | Questions with a known answer (what is X, how do I Y, syntax lookups); explaining a short snippet or error; one-line or one-spot edits (typo, rename one thing, bump a version, change a constant); running or writing a single shell or git command; formatting or converting small data; commit messages and short docs edits. |
| 2 | Sonnet | One clear, well-scoped change in one or two files: a small feature, a bug fix where the cause is shown or obvious (stack trace points at it), unit tests for a named function, routine refactors, a script, a Dockerfile, a CI workflow, a SQL query, reviewing a small diff. |
| 3 | Opus | Work across several files or layers inside an existing system: multi-file features, bugs with an unclear cause (intermittent, "randomly", only in prod), flaky tests, memory leaks, race conditions, performance work, schema changes with migrations, integrating auth or payments into an existing app, reviewing a large PR, design inside an existing codebase. |
| 4 | Fable | Open-ended or high-stakes work: new systems or apps from scratch, architecture and long-range planning, large migrations or rewrites (framework, language, monolith to services, cloud move), distributed systems design, security-critical design (auth systems, crypto, multi-tenant isolation), compliance-driven design. |

## Borderline rules

1. **Scope beats topic.** "Fix a typo in the auth service" is tier 1 even though auth is a hard topic. "Design the auth service" is tier 4.
2. **Known cause vs unknown cause.** A bug with a stack trace pointing at one line is tier 2. "Sometimes", "randomly", "only in production", "can't reproduce" push it to tier 3.
3. **Explain vs build.** Explaining a concept is tier 1 even for advanced concepts (e.g. "what is a CRDT?"). Comparing designs for *this* project with trade-offs is tier 3; choosing the architecture for a whole new system is tier 4.
4. **File count.** One or two files: tier 2 at most, unless the cause is unclear. "Across the codebase", "everywhere", "all services": tier 3 or more.
5. **From scratch.** A small standalone script from scratch is tier 2. A full app, platform or service from scratch is tier 4.
6. **Planning.** Planning a single feature is tier 3. Planning a product, a roadmap or a multi-team migration is tier 4.
7. **Security.** Fixing one known vulnerability (e.g. parameterise one SQL query) is tier 2. Auditing an app for vulnerabilities is tier 3. Designing the security model is tier 4.
8. **Vague messages** ("continue", "fix the failing test", "make it faster") have little signal. Label them by the most likely reading: "fix the failing test" is tier 2, "make it faster" with no detail is tier 3. The router's low-confidence rule handles the rest at run time.
9. **Pasted code or logs** do not raise the tier by themselves. Label by what is asked about them.
