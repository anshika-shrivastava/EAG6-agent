"""Perception layer.

Takes the raw output of one MCP tool call (a ``ToolResult``) and returns a
typed ``Observation`` that the decision layer can reason over without ever
looking at raw HTML, search snippets, or JSON blobs.

All LLM traffic goes through ``llm_gatewayV3``'s HTTP client, with structured
output enforced via the gateway's ``response_format=json_schema`` pathway — so
the LLM's reply is parsed and JSON-Schema-validated *inside the gateway*
before it ever reaches our code. No regex, no manual JSON loading.
"""

from __future__ import annotations

import os
from typing import Optional

from llm_gatewayV3.client import LLM

from schemas import Observation, Query, ToolResult

_GATEWAY_URL = os.environ.get("LLM_GATEWAY_V3_URL", "http://localhost:8101")
_PROVIDER = os.environ.get("EAG6_PROVIDER", "openrouter")

SYSTEM_PROMPT = """You are the PERCEPTION layer of a research agent.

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
"""


def _build_user_prompt(
    query: Query,
    tool_result: ToolResult,
    recent_scratchpad: list[Observation],
) -> str:
    history_lines: list[str] = []
    for i, obs in enumerate(recent_scratchpad[-3:], start=1):
        facts_str = "; ".join(obs.extracted_facts[:3])
        history_lines.append(
            f"  [{i}] confidence={obs.confidence}  facts: {facts_str or '(none)'}"
        )
    history_block = "\n".join(history_lines) if history_lines else "  (no prior observations)"

    return (
        f"USER QUERY:\n  {query.text}\n\n"
        f"RECENT OBSERVATIONS (most recent last):\n{history_block}\n\n"
        f"LATEST TOOL RESULT:\n"
        f"  tool: {tool_result.tool_name}\n"
        f"  ok:   {tool_result.ok}\n"
        f"  error:{tool_result.error or '(none)'}\n"
        f"  payload (raw, possibly truncated):\n"
        f"------\n{tool_result.payload}\n------\n\n"
        f"Now emit the Observation JSON."
    )


def observe(
    query: Query,
    tool_result: ToolResult,
    recent_scratchpad: list[Observation],
    *,
    llm: Optional[LLM] = None,
) -> Observation:
    """Run the perception step. Returns a validated Observation."""
    client = llm or LLM(base_url=_GATEWAY_URL)
    schema = Observation.model_json_schema()

    response = client.chat(
        prompt=_build_user_prompt(query, tool_result, recent_scratchpad),
        system=SYSTEM_PROMPT,
        provider=_PROVIDER,
        temperature=0.0,
        max_tokens=600,
        response_format={
            "type": "json_schema",
            "schema": schema,
            "name": "Observation",
            "strict": True,
        },
    )

    parsed = response.get("parsed")
    if parsed is None:
        # Gateway returned text-only — fall back to parsing the raw text.
        # This branch is defensive; the gateway already validates `parsed`.
        return Observation.model_validate_json(response["text"])
    return Observation.model_validate(parsed)
