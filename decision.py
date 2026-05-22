"""Decision layer.

Looks at the query, the durable memory, the in-run scratchpad, and the
history of past decisions, and chooses ONE next action to take. The action
is one of five typed variants (Search / Fetch / Remember / Recall / Final),
returned via a Pydantic discriminated union wrapped in ``DecisionEnvelope``.

The LLM is forced to emit JSON conforming to the envelope schema via the
gateway's ``response_format`` channel, so we never parse free-form text.
"""

from __future__ import annotations

import os
from typing import Optional

from llm_gatewayV3.client import LLM

from schemas import (
    Action,
    AgentState,
    DecisionEnvelope,
)

_GATEWAY_URL = os.environ.get("LLM_GATEWAY_V3_URL", "http://localhost:8101")
_PROVIDER = os.environ.get("EAG6_PROVIDER", "openrouter")

SYSTEM_PROMPT = """You are the DECISION layer of a research agent.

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
"""


def _format_state(state: AgentState) -> str:
    durable_lines = "\n".join(
        f"  - {f.key}: {f.value}" for f in state.durable.facts
    ) or "  (empty)"

    history_lines: list[str] = []
    for rec in state.history[-6:]:
        a = rec.action
        if a.kind == "search":
            desc = f'search("{a.query}")'
        elif a.kind == "fetch":
            desc = f"fetch({a.url})"
        elif a.kind == "remember":
            desc = f'remember({a.key}="{a.value}")'
        elif a.kind == "recall":
            desc = f'recall(prefix="{a.key_prefix}")'
        else:
            desc = "final"
        history_lines.append(f"  [iter {rec.iteration}] {desc}")
    history_block = "\n".join(history_lines) or "  (no prior decisions)"

    scratch_lines: list[str] = []
    for i, obs in enumerate(state.scratchpad, start=1):
        facts = "; ".join(obs.extracted_facts) or "(no facts)"
        scratch_lines.append(
            f"  [{i}] conf={obs.confidence} -> {facts}"
        )
        if obs.entities:
            scratch_lines.append(f"       entities: {', '.join(obs.entities[:8])}")
    scratch_block = "\n".join(scratch_lines) or "  (empty scratchpad)"

    return (
        f"USER QUERY:\n  {state.query.text}\n\n"
        f"DURABLE MEMORY (persists across runs):\n{durable_lines}\n\n"
        f"PAST DECISIONS (this run):\n{history_block}\n\n"
        f"SCRATCHPAD (observations from earlier tool calls):\n{scratch_block}\n\n"
        f"Now choose ONE next action. Emit JSON with shape "
        f'{{"action": {{...}}}} as required by the schema.'
    )


def choose(state: AgentState, *, llm: Optional[LLM] = None) -> Action:
    """Pick the next action. Returns the typed Action (discriminated union
    member), not the envelope."""
    client = llm or LLM(base_url=_GATEWAY_URL)
    schema = DecisionEnvelope.model_json_schema()

    response = client.chat(
        prompt=_format_state(state),
        system=SYSTEM_PROMPT,
        provider=_PROVIDER,
        temperature=0.0,
        max_tokens=600,
        response_format={
            "type": "json_schema",
            "schema": schema,
            "name": "DecisionEnvelope",
            "strict": True,
        },
    )

    parsed = response.get("parsed")
    if parsed is None:
        envelope = DecisionEnvelope.model_validate_json(response["text"])
    else:
        envelope = DecisionEnvelope.model_validate(parsed)
    return envelope.action
