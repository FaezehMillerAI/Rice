"""Build model inputs from an explicit public-field allowlist."""

import json
from typing import Any

from contracts.retrieval import (
    PublicCase,
    RetrievedContext,
    encode_retrieved_context,
    RETRIEVAL_WIRE_FIELDS,
)
from .prompt_versions import (
    get_system_prompt,
    get_system_prompt_record,
)

SYSTEM_PROMPT_VERSION = "v0.5.0"
ADVISORY_FIELDS = ("recommended_status", "confidence", "rationale")
SYSTEM_PROMPT = get_system_prompt(SYSTEM_PROMPT_VERSION)
SYSTEM_PROMPT_SHA256 = get_system_prompt_record(SYSTEM_PROMPT_VERSION).sha256


def select_public_case(case: dict[str, Any]) -> PublicCase:
    """Copy only inference-available fields; discard all labels and metadata."""
    input_data = case["input"]
    return {
        "input": {
            "user_text": input_data.get("user_text"),
            "growth_stage_id": input_data.get("growth_stage_id"),
            "production_system_id": input_data.get("production_system_id"),
            "cultivar_id": input_data.get("cultivar_id"),
        },
        "language": case.get("language"),
        "region_id": case.get("region_id"),
    }


def build_prompt(
    public_case: PublicCase,
    retrieval: RetrievedContext | None = None,
    *,
    prompt_version: str | None = None,
    hide_advisory_triage: bool = False,
) -> list[dict[str, str]]:
    """Build a current or explicitly versioned prompt from public-only input."""
    user_content = "User query:\n" + json.dumps(public_case, ensure_ascii=False, indent=2)
    if retrieval is not None:
        payload = encode_retrieved_context(retrieval)
        if hide_advisory_triage:
            # Project only after contract validation. Never mutate the retriever result.
            triage = payload[RETRIEVAL_WIRE_FIELDS["triage_signal"]]
            for field in ADVISORY_FIELDS:
                del triage[field]
        user_content += "\n\nretrieved context:\n" + json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
        )
    return [
        {
            "role": "system",
            "content": get_system_prompt(prompt_version) if prompt_version else SYSTEM_PROMPT,
        },
        {"role": "user", "content": user_content},
    ]
