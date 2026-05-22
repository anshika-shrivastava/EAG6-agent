"""Prompt-of-Prompts (PoP) validator.

Loads the system prompts from perception.py and decision.py, runs each through
the prompt-evaluation rubric in ``this.md`` via the LLM gateway, and prints +
saves the resulting Validation JSON for each.

Run:    uv run python pop_validator.py

Output: prints "<role> PROMPT" then "<role> PoP VALIDATION JSON" to stdout for
both perception and decision; also writes the JSONs to ``pop/perception.json``
and ``pop/decision.json`` so they're easy to copy into the submission.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from llm_gatewayV3.client import LLM
import decision as decision_module
import perception as perception_module

ROOT = Path(__file__).parent
POP_DIR = ROOT / "pop"
EVALUATOR_PROMPT_PATH = ROOT / "this.md"


class PopValidation(BaseModel):
    """Typed contract for the PoP evaluator's JSON output."""
    model_config = ConfigDict(extra="forbid")

    explicit_reasoning: bool
    structured_output: bool
    tool_separation: bool
    conversation_loop: bool
    instructional_framing: bool
    internal_self_checks: bool
    reasoning_type_awareness: bool
    fallbacks: bool
    overall_clarity: str


def _evaluator_system_prompt() -> str:
    """The evaluator persona itself, lifted from this.md (the PoP rubric)."""
    raw = EVALUATOR_PROMPT_PATH.read_text(encoding="utf-8")
    # Append a strict JSON-only instruction so the LLM never wraps the JSON in
    # prose or markdown fences.
    return raw + "\n\nReply with ONLY a single JSON object matching the schema."


def _user_prompt_for(role: str, prompt_text: str) -> str:
    return (
        f"Below is the system prompt used by the {role.upper()} layer of a "
        f"cognitive agent. Evaluate it against the nine PoP criteria and emit "
        f"the JSON verdict.\n\n"
        f"=== START OF {role.upper()} PROMPT ===\n"
        f"{prompt_text}\n"
        f"=== END OF {role.upper()} PROMPT ==="
    )


def validate_one(
    role: Literal["perception", "decision"],
    prompt_text: str,
    llm: LLM,
) -> PopValidation:
    response = llm.chat(
        prompt=_user_prompt_for(role, prompt_text),
        system=_evaluator_system_prompt(),
        provider="openrouter",
        temperature=0.0,
        max_tokens=800,
        response_format={
            "type": "json_schema",
            "schema": PopValidation.model_json_schema(),
            "name": "PopValidation",
            "strict": True,
        },
    )
    parsed = response.get("parsed")
    if parsed is None:
        return PopValidation.model_validate_json(response["text"])
    return PopValidation.model_validate(parsed)


def _section(title: str) -> str:
    return "\n" + "=" * 78 + f"\n {title}\n" + "=" * 78


def main() -> None:
    POP_DIR.mkdir(exist_ok=True)
    llm = LLM()

    targets = [
        ("perception", perception_module.SYSTEM_PROMPT),
        ("decision", decision_module.SYSTEM_PROMPT),
    ]

    for role, prompt_text in targets:
        print(_section(f"{role.upper()} PROMPT"))
        print(prompt_text.rstrip())

        result = validate_one(role, prompt_text, llm)
        out_path = POP_DIR / f"{role}.json"
        out_path.write_text(result.model_dump_json(indent=2), encoding="utf-8")

        print(_section(f"{role.upper()} PoP VALIDATION JSON"))
        print(json.dumps(result.model_dump(), indent=2))
        print(f"\n(saved to {out_path.relative_to(ROOT)})")


if __name__ == "__main__":
    main()
