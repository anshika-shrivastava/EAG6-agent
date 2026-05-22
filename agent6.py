"""EAG6 cognitive agent — loop wiring.

Usage:
    uv run python agent6.py "<your question>"

The loop is intentionally tiny:

    state = memory.fresh_state(query)
    for i in range(MAX_ITERS):
        action = decision.choose(state)
        if action is FinalAnswer:
            print(action.answer); break
        tool_result = action.execute(action)
        observation = perception.observe(tool_result)
        state.scratchpad.append(observation)

Everything else (typing, prompt assembly, MCP setup, LLM gateway routing,
durable-memory IO) lives in the four cognitive modules. This file only
sequences them.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
import uuid
from datetime import datetime
from typing import Callable, TypeVar

import httpx

import action as action_layer
import decision
import memory
import perception
from llm_gatewayV3.client import LLM
from schemas import (
    AgentState,
    DecisionRecord,
    FinalAnswer,
    Query,
)

T = TypeVar("T")


def _with_gateway_retry(label: str, fn: Callable[[], T], attempts: int = 2) -> T:
    """Run a single gateway LLM call with one quick retry on transient 5xx.

    A 503 from llm_gatewayV3 means "all providers unavailable right now" — it
    is almost always a momentary upstream hiccup that clears on retry. Without
    this guard, one bad LLM call kills the whole agent run.
    """
    last: Exception | None = None
    for attempt in range(1, attempts + 1):
        try:
            return fn()
        except httpx.HTTPStatusError as e:
            last = e
            if 500 <= e.response.status_code < 600 and attempt < attempts:
                print(f"  ⟳ gateway {e.response.status_code} on {label} — retrying once after 2s")
                time.sleep(2)
                continue
            raise
    assert last is not None
    raise last

MAX_ITERS = 10  # 2x the largest expected per-query budget (Query D ~5 iters)


def _action_fingerprint(action) -> str:
    """A stable string identifying an action for loop-detection."""
    if action.kind == "search":
        return f"search:{action.query.lower().strip()}"
    if action.kind == "fetch":
        return f"fetch:{action.url}"
    if action.kind == "remember":
        return f"remember:{action.key}"
    if action.kind == "recall":
        return f"recall:{action.key_prefix}"
    return "final"


def _bar(label: str) -> str:
    return f"\n──── {label} " + "─" * max(0, 70 - len(label))


def _print_action(i: int, action) -> None:
    if action.kind == "search":
        print(f"  → action: search({action.query!r})")
    elif action.kind == "fetch":
        print(f"  → action: fetch({action.url})")
    elif action.kind == "remember":
        print(f"  → action: remember({action.key}={action.value!r})")
    elif action.kind == "recall":
        print(f"  → action: recall(prefix={action.key_prefix!r})")
    elif action.kind == "final":
        print(f"  → action: final answer")
    print(f"    rationale: {getattr(action, 'rationale', '(none)')}")


def _print_observation(obs) -> None:
    print(f"  ← observation: confidence={obs.confidence}")
    for f in obs.extracted_facts[:5]:
        print(f"      • {f}")
    if obs.entities:
        print(f"      entities: {', '.join(obs.entities[:6])}")


async def run(query_text: str) -> None:
    query = Query(text=query_text, run_id=str(uuid.uuid4())[:8])

    print(_bar("EAG6 agent"))
    print(f"query:  {query.text}")
    print(f"run_id: {query.run_id}")
    print(f"time:   {datetime.now().isoformat(timespec='seconds')}")

    state: AgentState = memory.fresh_state(query)
    if state.durable.facts:
        print(_bar("durable memory (loaded from state/memory.json)"))
        for f in state.durable.facts:
            print(f"  - {f.key}: {f.value}")

    llm = LLM()

    seen_actions: set[str] = set()

    async with action_layer.mcp_session() as session:
        for i in range(MAX_ITERS):
            print(_bar(f"iteration {i + 1}/{MAX_ITERS}"))

            chosen = _with_gateway_retry(
                "decision.choose", lambda: decision.choose(state, llm=llm)
            )

            # Anti-loop guard: never execute the same action twice in one run.
            # The decision LLM sometimes retries a failed fetch in a tight loop
            # — that burns credits. If it tries to repeat, we force a final
            # answer built from whatever facts the scratchpad already holds.
            fp = _action_fingerprint(chosen)
            if fp in seen_actions and not isinstance(chosen, FinalAnswer):
                print(f"  ! decision tried to repeat {fp!r} — forcing final answer")
                gathered: list[str] = []
                for obs in state.scratchpad:
                    gathered.extend(obs.extracted_facts)
                summary = "; ".join(gathered[:8]) or "(no facts gathered)"
                chosen = FinalAnswer(
                    answer=(
                        "Loop aborted to conserve credit: decision layer kept "
                        f"choosing the same action {fp!r}. Best-effort answer "
                        f"from gathered facts: {summary}"
                    ),
                    citations=[],
                )
            seen_actions.add(fp)

            _print_action(i + 1, chosen)
            record = DecisionRecord(iteration=i + 1, action=chosen)
            memory.append_decision(state, record)

            if isinstance(chosen, FinalAnswer):
                print(_bar("FINAL ANSWER"))
                print(chosen.answer)
                if chosen.citations:
                    print("\nCitations:")
                    for c in chosen.citations:
                        print(f"  - {c}")
                print(_bar(f"converged in {i + 1} iteration(s)"))
                return

            tool_result = await action_layer.execute(chosen, session, query)
            if not tool_result.ok:
                print(f"  ! tool error: {tool_result.error}")

            obs = _with_gateway_retry(
                "perception.observe",
                lambda: perception.observe(query, tool_result, state.scratchpad, llm=llm),
            )
            record.produced_observation = obs
            memory.append_observation(state, obs)
            _print_observation(obs)

        print(_bar(f"did NOT converge within {MAX_ITERS} iterations"))


def main() -> None:
    parser = argparse.ArgumentParser(description="EAG6 cognitive agent")
    parser.add_argument("query", help="The user query to answer.")
    args = parser.parse_args()
    try:
        asyncio.run(run(args.query))
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
