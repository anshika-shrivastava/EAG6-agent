"""Memory layer.

Owns the durable JSON file at ``state/memory.json`` and the in-run scratchpad.
Every public function takes and returns typed Pydantic models from ``schemas``
— no free-form dicts cross the boundary.

The file is rewritten atomically (write-tmp then ``os.replace``) so a crash
mid-write never corrupts it. ``state/`` is gitignored and cleanable between
assignment attempts: ``rm -rf state/`` is the supported reset path.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

from schemas import (
    AgentState,
    DecisionRecord,
    DurableFact,
    DurableMemory,
    Observation,
    Query,
)

STATE_DIR = Path(__file__).parent / "state"
MEMORY_PATH = STATE_DIR / "memory.json"


def _ensure_state_dir() -> None:
    STATE_DIR.mkdir(parents=True, exist_ok=True)


def load_durable() -> DurableMemory:
    """Read the persistent file, returning an empty DurableMemory if missing."""
    if not MEMORY_PATH.exists():
        return DurableMemory()
    try:
        raw = MEMORY_PATH.read_text(encoding="utf-8")
        return DurableMemory.model_validate_json(raw)
    except (json.JSONDecodeError, OSError, ValueError):
        # Corrupt or unparseable file: start fresh rather than crash. The agent
        # operator can inspect state/ before rerunning.
        return DurableMemory()


def save_durable(memory: DurableMemory) -> None:
    """Atomic write: serialize to .tmp then rename. Safe under concurrent runs
    on the same machine (the rename is atomic on POSIX)."""
    _ensure_state_dir()
    tmp = MEMORY_PATH.with_suffix(".json.tmp")
    tmp.write_text(memory.model_dump_json(indent=2), encoding="utf-8")
    os.replace(tmp, MEMORY_PATH)


def persist_fact(key: str, value: str, run_id: str) -> DurableFact:
    """Append or overwrite a durable fact by key. Returns the stored fact."""
    mem = load_durable()
    fact = DurableFact(
        key=key,
        value=value,
        written_at=datetime.now(timezone.utc),
        run_id=run_id,
    )
    # Replace any prior fact with the same key — keys are unique by design.
    mem.facts = [f for f in mem.facts if f.key != key] + [fact]
    save_durable(mem)
    return fact


def recall_facts(key_prefix: str = "") -> list[DurableFact]:
    """Return durable facts whose key starts with ``key_prefix``. Empty prefix
    returns everything."""
    mem = load_durable()
    if not key_prefix:
        return list(mem.facts)
    return [f for f in mem.facts if f.key.startswith(key_prefix)]


# ---------------------------------------------------------------------------
# In-run state helpers
# ---------------------------------------------------------------------------

def fresh_state(query: Query) -> AgentState:
    """Build a fresh AgentState for a new run, seeded with durable memory."""
    return AgentState(query=query, durable=load_durable())


def append_observation(state: AgentState, obs: Observation) -> None:
    state.scratchpad.append(obs)


def append_decision(state: AgentState, record: DecisionRecord) -> None:
    state.history.append(record)
