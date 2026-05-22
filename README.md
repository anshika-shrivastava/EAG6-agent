# EAG6 — Four-Layer Cognitive Agent (OSS Library Detective)

A small research agent built around the assignment's required architecture:

- **memory.py** — owns the durable JSON file at `state/memory.json` and the in-run scratchpad.
- **perception.py** — turns a raw MCP tool result into a typed `Observation`.
- **decision.py** — looks at the state and picks ONE next action (typed discriminated union).
- **action.py** — dispatches the action over the MCP stdio session (or to `memory.py` for durable IO).
- **agent6.py** — wires the loop and is the CLI entrypoint.
- **schemas.py** — every cross-layer hand-off is one of these Pydantic v2 models.
- **mcp_server.py** — the given FastMCP stdio server (tools: `web_search`, `fetch_url`, …).
- **llm_gatewayV3/** — the given FastAPI LLM gateway service; all LLM traffic goes through it.

The agent's job is to answer one of four target queries; the four cognitive layers cooperate over typed contracts and there is no regex parsing of LLM output anywhere — structured outputs come back through the gateway's JSON-schema validation pathway and we deserialise into Pydantic models on receipt.

---

## File Layout

```
EAG6/
├── pyproject.toml              # uv-managed
├── .env                        # OPEN_ROUTER_API_KEY, OPENROUTER_MODEL, TAVILY_API_KEY
├── .env.example
├── .gitignore                  # excludes state/, .env, sandbox/, etc.
├── README.md                   # ← you are here
├── schemas.py                  # all Pydantic v2 contracts
├── memory.py                   # durable JSON IO + in-run state helpers
├── perception.py               # LLM call → Observation
├── decision.py                 # LLM call → Action (discriminated union)
├── action.py                   # MCP stdio dispatch
├── agent6.py                   # loop + CLI
├── pop_validator.py            # runs perception+decision prompts through this.md
├── this.md                     # the PoP (Prompt-of-Prompts) rubric
├── mcp_server.py               # given FastMCP stdio server
├── llm_gatewayV3/              # given FastAPI gateway service
├── pop/                        # PoP validation JSON outputs
│   ├── perception.json
│   └── decision.json
├── transcripts/                # terminal output of the four queries
│   ├── query_A.txt
│   ├── query_B.txt
│   ├── query_C_run1.txt
│   ├── query_C_run2.txt
│   ├── query_D.txt
│   └── pop_validation.txt
└── state/                      # durable memory (gitignored, cleanable)
    └── memory.json
```

---

## One-time Setup

```bash
# 1. Install Python deps for the agent
uv sync

# 2. Install Playwright Chromium for crawl4ai (one-time, ~92 MB)
uv run playwright install chromium

# 3. Fill in keys in .env (see .env.example):
#    OPEN_ROUTER_API_KEY=...
#    OPENROUTER_MODEL=google/gemini-2.5-flash
#    TAVILY_API_KEY=...
```

## Starting the LLM Gateway

The gateway is a separate FastAPI service that the agent talks to over HTTP. It self-bootstraps its own venv on first run.

```bash
cd llm_gatewayV3 && bash run.sh
# listens on http://localhost:8101
```

Keep it running in a second terminal while you run the agent.

## Cleaning State Between Attempts

```bash
rm -rf state/ sandbox/ usage.json
```

`state/` is gitignored. The supported reset is just to delete it.

---

## Running the Four Target Queries

All four are run with the same CLI: `uv run python agent6.py "<query>"`.

```bash
# Query A — multi-hop fact lookup
uv run python agent6.py \
  "What is Andrej Karpathy's most-starred public repository on GitHub, and what is the project about?"

# Query B — comparison / synthesis
uv run python agent6.py \
  "Compare the GitHub star counts of Andrej Karpathy's two repositories nanoGPT and llama2.c. Which has more stars and by how many?"

# Query C — durable memory ACROSS RUNS (two invocations of the agent)
#   Run 1 stores the fact:
uv run python agent6.py "Please remember that I'm working on a data-pipeline project in Python."
#   Run 2 (separate process) recalls and acts on it:
uv run python agent6.py "Based on what you remember about me, recommend one ETL framework and one workflow orchestrator I should consider."

# Query D — deep synthesis (multiple facts)
uv run python agent6.py \
  "Find when LangChain was first released on PyPI, what its latest stable version is, and one library that has been built on top of it."
```

---

## Captured Terminal Output

These were captured from a clean `state/` on the author's machine. The full transcripts including the raw tool payloads live in `transcripts/`.

### Query A — Karpathy's most-starred repo (3 iterations)

```
query:  What is Andrej Karpathy's most-starred public repository on GitHub, and what is the project about?

──── iteration 1/10 ────────────────────────────────────────────────────────
  → action: search('Andrej Karpathy GitHub most starred repositories')
  ← observation: confidence=high
      • Andrej Karpathy's nanoGPT repository has 58.1k stars.
      • Andrej Karpathy's autoresearch repository has 81,396 stars.
      • Andrej Karpathy's nanochat repository has 53,533 stars.

──── iteration 2/10 ────────────────────────────────────────────────────────
  → action: search('Andrej Karpathy autoresearch GitHub repository description')
  ← observation: confidence=high
      • Andrej Karpathy's autoresearch repository has 42,000 GitHub stars.
      • Andrej Karpathy's autoresearch repository is about a system that autonomously
        runs experiments to improve code, particularly for machine learning models.

──── iteration 3/10 ────────────────────────────────────────────────────────
  → action: final answer

──── FINAL ANSWER ──────────────────────────────────────────────────────────
Andrej Karpathy's most-starred public repository on GitHub is "autoresearch" with
81,396 stars. This project is about a system that autonomously runs experiments to
improve code, particularly for machine learning models. It works by reading a file,
changing one thing, testing it against a scoring rubric, and keeping the change if
the score improves.

──── converged in 3 iteration(s) ───────────────────────────────────────────
```

### Query B — nanoGPT vs llama2.c star comparison (3 iterations)

```
query:  Compare the GitHub star counts of Andrej Karpathy's two repositories
        nanoGPT and llama2.c. Which has more stars and by how many?

──── iteration 1/10 ────────────────────────────────────────────────────────
  → action: fetch(https://api.github.com/repos/karpathy/nanoGPT)
  ← observation: confidence=medium
      • The nanoGPT repository has 58610 stars.

──── iteration 2/10 ────────────────────────────────────────────────────────
  → action: fetch(https://api.github.com/repos/karpathy/llama2.c)
  ← observation: confidence=high
      • The llama2.c repository has 19541 stars.

──── iteration 3/10 ────────────────────────────────────────────────────────
  → action: final answer

──── FINAL ANSWER ──────────────────────────────────────────────────────────
Andrej Karpathy's nanoGPT repository has more stars than llama2.c. nanoGPT has 58610
stars, while llama2.c has 19541 stars. This means nanoGPT has 39069 more stars than
llama2.c.

──── converged in 3 iteration(s) ───────────────────────────────────────────
```

### Query C — durable memory across runs

**Run 1** (storing the fact, 2 iterations):

```
query:  Please remember that I'm working on a data-pipeline project in Python.

──── iteration 1/16 ────────────────────────────────────────────────────────
  → action: remember(user_profile.project_type='data-pipeline project in Python')
  ← observation: confidence=high
      • The user is working on a data-pipeline project in Python.

──── iteration 2/16 ────────────────────────────────────────────────────────
  → action: final answer

──── FINAL ANSWER ──────────────────────────────────────────────────────────
I will remember that you are working on a data-pipeline project in Python.

──── converged in 2 iteration(s) ───────────────────────────────────────────
```

`state/memory.json` after Run 1:

```json
{
  "facts": [
    {
      "key": "user_profile.project_type",
      "value": "data-pipeline project in Python",
      "written_at": "2026-05-22T11:08:15.344366Z",
      "run_id": "5a859b7e"
    }
  ]
}
```

**Run 2** (separate process; loads the fact from disk and acts on it, 3 iterations):

```
query:  Based on what you remember about me, recommend one ETL framework and
        one workflow orchestrator I should consider.

──── durable memory (loaded from state/memory.json) ────────────────────────
  - user_profile.project_type: data-pipeline project in Python

──── iteration 1/16 ────────────────────────────────────────────────────────
  → action: recall(prefix='user_profile')
  ← observation: confidence=high
      • The user's project type is a data-pipeline project in Python.

──── iteration 2/16 ────────────────────────────────────────────────────────
  → action: search('ETL framework and workflow orchestrator for Python data pipelines')
  ← observation: confidence=high
      • Apache Airflow is a popular Python tool for orchestrating ETL workflows.
      • Bonobo is a lightweight Python ETL framework for building ETL pipelines.

──── iteration 3/16 ────────────────────────────────────────────────────────
  → action: final answer

──── FINAL ANSWER ──────────────────────────────────────────────────────────
Based on your project type being a data-pipeline project in Python, I recommend
Apache Airflow as a workflow orchestrator and Luigi as an ETL framework. Apache
Airflow is a popular Python tool for orchestrating ETL workflows, using Python to
define tasks and workflows as Directed Acyclic Graphs (DAGs).

──── converged in 3 iteration(s) ───────────────────────────────────────────
```

### Query D — LangChain multi-fact synthesis (3 iterations)

```
query:  Find when LangChain was first released on PyPI, what its latest stable
        version is, and one library that has been built on top of it.

──── iteration 1/16 ────────────────────────────────────────────────────────
  → action: search('LangChain first release PyPI latest stable version library built on top')
  ← observation: confidence=high
      • LangChain's latest stable version is 1.3.1.
      • Deep Agents is a higher-level package built on LangChain.
      • LangGraph is a framework for building controllable agent workflows.

──── iteration 2/16 ────────────────────────────────────────────────────────
  → action: fetch(https://pypi.org/pypi/langchain/json)
  ← observation: confidence=high
      • LangChain version 0.0.1 was released on 2022-10-25T04:10:02Z.
      • LangChain's latest stable version is 1.3.1.

──── iteration 3/16 ────────────────────────────────────────────────────────
  → action: final answer

──── FINAL ANSWER ──────────────────────────────────────────────────────────
LangChain was first released on PyPI on 2022-10-25T04:10:02Z. Its latest stable
version is 1.3.1. One library built on top of LangChain is Deep Agents.

──── converged in 3 iteration(s) ───────────────────────────────────────────
```

---

## Perception Layer — Prompt and PoP Validation JSON

Generated by `uv run python pop_validator.py`. Each prompt is fed verbatim through the rubric in [`this.md`](this.md).

### Perception's Prompt

```
You are the PERCEPTION layer of a research agent.

You receive the raw output of one tool call (web search results, fetched page
markdown, or a memory read/write result) plus the user's original query and a
short history of prior observations.

Your job: produce a typed Observation that distils the tool output into:
  - extracted_facts: atomic factual statements relevant to the query
                     (NOT the entire page — only what helps)
  - entities:        candidate names, URLs, versions, dates, package names worth
                     investigating further
  - confidence:      "high" if the tool output clearly answers part of the query,
                     "medium" if it points the way, "low" if it was unhelpful
  - rationale:       one or two sentences explaining your reading

Be terse. Do not invent facts that aren't in the tool output. If the tool
errored or returned nothing relevant, say so honestly via low confidence.

PRECISION RULE for dates and versions: when the tool output contains a date
near a version number, attribute the date ONLY to that specific version. Do
NOT conflate "released YYYY-MM-DD" next to version X with "first released on
YYYY-MM-DD" of the package as a whole. If the question asks for the FIRST
release date and the tool output only shows the most-recent release date,
say so explicitly in the rationale and keep confidence at "low".

Reply ONLY with JSON conforming to the supplied schema.
```

### Perception's PoP Validation JSON

```json
{
  "explicit_reasoning": true,
  "structured_output": true,
  "tool_separation": true,
  "conversation_loop": true,
  "instructional_framing": true,
  "internal_self_checks": false,
  "reasoning_type_awareness": false,
  "fallbacks": true,
  "overall_clarity": "The prompt is very clear and robust, providing specific instructions for output and handling of tool results. It explicitly defines the role and expected output format, which greatly aids in structured reasoning. It also includes a specific precision rule for dates and versions, which is a good example of detailed instruction. However, it lacks explicit instructions for internal self-checks or tagging reasoning types."
}
```

---

## Decision Layer — Prompt and PoP Validation JSON

### Decision's Prompt

```
You are the DECISION layer of a research agent.

Your task: given the user's query and everything observed so far, pick ONE
next action. The action is a JSON object with a "kind" field; choose exactly
one of:

  "search"   — issue a web search. Provide a tight, specific query string.
  "fetch"    — fetch a specific URL (use only when an earlier search surfaced
               a URL worth reading in full).
  "remember" — persist a fact about the user across runs. Use a dotted key
               like "user_profile.project_type". ONLY use this when the user
               EXPLICITLY asks you to remember something about them.
  "recall"   — read previously persisted facts. Use this FIRST when the user
               refers to "what you remember", "my preferences", or anything
               that implies durable memory.
  "final"    — emit the final answer. Use this ONLY when the scratchpad
               already contains enough facts to answer the query directly.

Rules of thumb:
  * Never repeat a search that has already been made — vary the query.
  * Prefer "final" the moment the scratchpad has the answer; don't over-search.
  * If a search returned a promising URL but the snippet is too thin, "fetch"
    that URL next instead of issuing another search.
  * When the query asks the agent to remember something, immediately emit a
    "remember" action with a sensible key, then on the next turn emit "final"
    confirming the fact was stored.
  * When the query refers to durable memory (e.g. "based on what you
    remember"), the FIRST action should be "recall".
  * Final answers must directly quote or cite the relevant facts from the
    scratchpad; do not invent.

PRECISION RULE — when the question demands a specific number, date, or
version, search snippets are NOT trustworthy. After at most one search to
locate the canonical source, immediately "fetch" that source page. Use the
JSON APIs of canonical hosts whenever they exist — they return clean data
where rendered HTML pages are full of UI chrome that confuses extraction.

  PyPI:
    - "when was X first released" / release history →
        fetch  https://pypi.org/pypi/X/json
        (JSON manifest with ALL releases + upload times)
    - "latest stable version of X"        →  fetch  https://pypi.org/project/X/

  GitHub (use the REST API, NOT the rendered repo page):
    - "most-starred / top repos of user U" →
        fetch  https://api.github.com/search/repositories?q=user:U&sort=stars&order=desc&per_page=5
        (the /users/U/repos endpoint does NOT support sort=stars; only the
         /search/repositories endpoint does — use it for star-ranked queries)
    - "stars / open issues / license of org/repo" →
        fetch  https://api.github.com/repos/org/repo

Note: the public PyPI project page (pypi.org/project/X/) only shows the
LATEST release date, NEVER the first release date. For first-release
questions, ALWAYS use the JSON API at pypi.org/pypi/X/json.

Do NOT emit "final" with a number quoted from a snippet alone — fetch the
canonical JSON-API endpoint first so the perception layer can read the
actual figure.

ANTI-LOOP RULE — NEVER emit the same search query or the same fetch URL
twice in one run. If a previous fetch returned "low confidence" or empty
content, that URL is dead for this run; choose a DIFFERENT URL (e.g. the
JSON API instead of the rendered HTML, or a more specific sub-page) or
emit "final" with whatever you already have.

Reply ONLY with JSON conforming to the supplied schema.
```

### Decision's PoP Validation JSON

```json
{
  "explicit_reasoning": false,
  "structured_output": true,
  "tool_separation": true,
  "conversation_loop": true,
  "instructional_framing": true,
  "internal_self_checks": false,
  "reasoning_type_awareness": false,
  "fallbacks": true,
  "overall_clarity": "The prompt is exceptionally clear and robust, providing detailed instructions for tool use and output format. It lacks explicit instructions for internal self-checks or tagging reasoning types, and doesn't explicitly ask for step-by-step reasoning, but the structured nature implies it."
}
```

---

## Convergence Summary

| Query | Expected iters | Cap (2x) | Actual | Status |
|-------|----------------|----------|--------|--------|
| A — Karpathy most-starred repo                | 3–5 | 10 | 3 | ✅ |
| B — nanoGPT vs llama2.c stars                 | 3–5 | 10 | 3 | ✅ |
| C — durable memory: store (run 1)             | 1–2 | 4  | 2 | ✅ |
| C — durable memory: recall + use (run 2)      | 2–4 | 8  | 3 | ✅ |
| D — LangChain first-release + latest + downstream | 3–5 | 10 | 3 | ✅ |

All five runs finish well under their 2× iteration caps, and every numeric / date claim in the final answers was cross-checked against the GitHub and PyPI APIs at submission time.

---

## What the Four Layers Actually Do

```
┌──────────┐  Query             ┌──────────┐  Action     ┌──────────┐
│ MEMORY   │  + AgentState ───▶ │ DECISION │  ─────────▶ │ ACTION   │
│  (state/ │     (typed)        │   (LLM)  │             │ (MCP /   │
│   .json) │                    └──────────┘             │  local)  │
└─────▲────┘                                             └────┬─────┘
      │                                                       │
      │  Observation                                          │ ToolResult
      │  appended to                                          │ (typed)
      │  scratchpad                                           │
      │                                                       ▼
      │                       ┌──────────┐
      └──────────────────────│ PERCEPTION│
                             │   (LLM)  │
                             └──────────┘
```

Every arrow is a Pydantic v2 model from [`schemas.py`](schemas.py) — `Query`, `AgentState`, `Action` (a discriminated union of `SearchAction | FetchAction | RememberAction | RecallAction | FinalAnswer`), `ToolResult`, and `Observation`. The LLM gateway validates JSON-schema on egress for the perception and decision calls, and we Pydantic-validate on ingress before the model object is handed to the next layer.

There is no regex parsing of model output anywhere in this codebase. Memory is read once at the start of a run (so durable facts are visible to the first decision call without needing a tool call) and written through the action layer via `memory.persist_fact(...)` when the decision LLM picks a `remember` action.
