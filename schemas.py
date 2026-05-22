"""Pydantic v2 contracts for every cross-layer boundary.

Every input/output between memory, perception, decision, action, and the LLM
gateway is one of the models in this file. No free-form dicts cross a layer.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal, Union

from pydantic import BaseModel, ConfigDict, Field


# ---------------------------------------------------------------------------
# Query
# ---------------------------------------------------------------------------

class Query(BaseModel):
    model_config = ConfigDict(extra="forbid")

    text: str
    run_id: str


# ---------------------------------------------------------------------------
# Memory layer
# ---------------------------------------------------------------------------

class DurableFact(BaseModel):
    """A fact persisted across runs in state/memory.json."""
    model_config = ConfigDict(extra="forbid")

    key: str
    value: str
    written_at: datetime
    run_id: str


class DurableMemory(BaseModel):
    """Top-level container persisted to disk."""
    model_config = ConfigDict(extra="forbid")

    facts: list[DurableFact] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Tool result (action -> perception)
# ---------------------------------------------------------------------------

ToolName = Literal["web_search", "fetch_url", "memory_write", "memory_read"]


class ToolResult(BaseModel):
    """Raw output of an MCP tool call. Perception layer interprets it."""
    model_config = ConfigDict(extra="forbid")

    tool_name: ToolName
    ok: bool
    payload: str
    error: str | None = None


# ---------------------------------------------------------------------------
# Perception layer output
# ---------------------------------------------------------------------------

class Observation(BaseModel):
    """Perception's structured reading of a ToolResult."""
    model_config = ConfigDict(extra="forbid")

    extracted_facts: list[str] = Field(
        description="Atomic factual statements relevant to the query."
    )
    entities: list[str] = Field(
        description="Candidate names, URLs, versions, dates worth investigating."
    )
    confidence: Literal["low", "medium", "high"]
    rationale: str = Field(description="One or two sentences explaining the reading.")


# ---------------------------------------------------------------------------
# Decision layer output - discriminated union of next actions
# ---------------------------------------------------------------------------

class SearchAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["search"] = "search"
    query: str = Field(description="The exact search query string to issue.")
    rationale: str


class FetchAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["fetch"] = "fetch"
    url: str = Field(description="Absolute URL to fetch and convert to markdown.")
    rationale: str


class RememberAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["remember"] = "remember"
    key: str = Field(description="Dotted key, e.g. 'user_profile.project_type'.")
    value: str = Field(description="The fact to persist verbatim.")
    rationale: str


class RecallAction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["recall"] = "recall"
    key_prefix: str = Field(
        default="",
        description="Empty string returns all facts; otherwise prefix-match.",
    )
    rationale: str


class FinalAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["final"] = "final"
    answer: str = Field(description="Direct, complete answer to the user's query.")
    citations: list[str] = Field(
        default_factory=list,
        description="URLs or fact references that support the answer.",
    )


Action = Annotated[
    Union[SearchAction, FetchAction, RememberAction, RecallAction, FinalAnswer],
    Field(discriminator="kind"),
]


class DecisionEnvelope(BaseModel):
    """Wrapper used as the JSON-schema response_format for the decision LLM call.

    A top-level `Action` cannot be the response_format directly because JSON
    schema's $ref-based union encoding confuses some providers. Wrapping in an
    object is robust across OpenRouter backends.
    """
    model_config = ConfigDict(extra="forbid")

    action: Action


class DecisionRecord(BaseModel):
    """Append-only loop history entry (in-run only, not persisted)."""
    model_config = ConfigDict(extra="forbid")

    iteration: int
    action: Action
    produced_observation: Observation | None = None


# ---------------------------------------------------------------------------
# Full in-run state (memory.py owns)
# ---------------------------------------------------------------------------

class AgentState(BaseModel):
    """The full state passed between layers within a single agent run."""
    model_config = ConfigDict(extra="forbid")

    query: Query
    durable: DurableMemory
    scratchpad: list[Observation] = Field(default_factory=list)
    history: list[DecisionRecord] = Field(default_factory=list)
