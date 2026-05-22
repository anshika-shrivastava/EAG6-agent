"""Action layer.

Receives a typed ``Action`` from the decision layer and dispatches it:

  * ``SearchAction``    → MCP tool ``web_search``
  * ``FetchAction``     → MCP tool ``fetch_url``
  * ``RememberAction``  → ``memory.persist_fact`` (local, durable JSON)
  * ``RecallAction``    → ``memory.recall_facts``  (local, durable JSON)
  * ``FinalAnswer``     → no-op; the loop in agent6 detects this and stops

Memory operations are deliberately NOT routed over MCP — the supplied
``mcp_server.py`` does not expose memory tools. Keeping the durable file owned
by ``memory.py`` end-to-end is also simpler and avoids reimplementing the
file contract on both sides of the stdio boundary.

The MCP server is launched as a subprocess once per agent run and the same
session is reused across iterations via an async context manager.
"""

from __future__ import annotations

import json
import sys
from contextlib import asynccontextmanager
from pathlib import Path

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

import memory
from schemas import (
    Action,
    FetchAction,
    FinalAnswer,
    Query,
    RecallAction,
    RememberAction,
    SearchAction,
    ToolResult,
)

MCP_SERVER_PATH = Path(__file__).parent / "mcp_server.py"


@asynccontextmanager
async def mcp_session():
    """Start the MCP server as a subprocess over stdio and yield a session.

    The server logs its own status to stderr; stdout is reserved for the
    JSON-RPC stream so we never touch it from the parent process.
    """
    params = StdioServerParameters(
        command=sys.executable,
        args=[str(MCP_SERVER_PATH)],
    )
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


def _tool_payload(result) -> str:
    """Serialize MCP tool result content list into a single string payload."""
    parts: list[str] = []
    for block in result.content or []:
        text = getattr(block, "text", None)
        if text is not None:
            parts.append(text)
        else:
            # Non-text content (image/blob): record as JSON for transparency.
            parts.append(json.dumps(block.model_dump(), default=str))
    return "\n".join(parts) if parts else ""


async def execute(action: Action, session: ClientSession, query: Query) -> ToolResult:
    """Dispatch one Action and return the typed ToolResult."""
    match action:
        case SearchAction():
            try:
                result = await session.call_tool(
                    "web_search",
                    {"query": action.query, "max_results": 5},
                )
                return ToolResult(
                    tool_name="web_search",
                    ok=not result.isError,
                    payload=_tool_payload(result),
                    error=None if not result.isError else "tool reported error",
                )
            except Exception as e:
                return ToolResult(
                    tool_name="web_search", ok=False, payload="", error=str(e)
                )

        case FetchAction():
            try:
                result = await session.call_tool("fetch_url", {"url": action.url})
                payload = _tool_payload(result)
                # crawl4ai pages can be long; cap to keep the perception prompt
                # under the OpenRouter free-tier context window.
                if len(payload) > 12000:
                    payload = payload[:12000] + "\n...[truncated]..."
                return ToolResult(
                    tool_name="fetch_url",
                    ok=not result.isError,
                    payload=payload,
                    error=None if not result.isError else "tool reported error",
                )
            except Exception as e:
                return ToolResult(
                    tool_name="fetch_url", ok=False, payload="", error=str(e)
                )

        case RememberAction():
            try:
                fact = memory.persist_fact(action.key, action.value, query.run_id)
                return ToolResult(
                    tool_name="memory_write",
                    ok=True,
                    payload=json.dumps(
                        {"stored": {"key": fact.key, "value": fact.value}}
                    ),
                )
            except Exception as e:
                return ToolResult(
                    tool_name="memory_write", ok=False, payload="", error=str(e)
                )

        case RecallAction():
            try:
                facts = memory.recall_facts(action.key_prefix)
                return ToolResult(
                    tool_name="memory_read",
                    ok=True,
                    payload=json.dumps(
                        {"facts": [{"key": f.key, "value": f.value} for f in facts]}
                    ),
                )
            except Exception as e:
                return ToolResult(
                    tool_name="memory_read", ok=False, payload="", error=str(e)
                )

        case FinalAnswer():
            # Never executed via this dispatch path — the loop terminates first.
            return ToolResult(
                tool_name="web_search",
                ok=True,
                payload="(final answer, no tool call)",
            )
