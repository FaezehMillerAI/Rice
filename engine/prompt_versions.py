"""Immutable system-prompt history and exact replay helpers.

Existing records must never be edited.  A prompt change is introduced by adding
a new record and moving ``SYSTEM_PROMPT_VERSION`` in ``engine.prompting`` to the
new version.  The expanded output-contract text is intentionally snapshotted so
that later contract edits cannot silently rewrite an earlier prompt.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping


_OUTPUT_CONTRACT_V0_2 = """OUTPUT CONTRACT:
Return exactly one compact JSON object. The first character must be { and the last character must be }.
Always include exactly these eight keys, each once, in this order:
status, observations_needed, differential, actions, escalation_required, grounding, safety_flags, user_response.
All eight keys are required even when no additional evidence is supplied.

FIELD RULES:
- status: "needs_more_information", "provisional_assessment", or "escalation_required".
- observations_needed: an array of question ID strings. ASK requires at least one question ID. Prefer supplied question IDs.
- differential: an array of cause ID strings; use [] if no candidate can be identified.
- actions: an array of action strings; use [] if none.
- escalation_required: true exactly when status is "escalation_required"; otherwise false. Use a boolean.
- grounding: an array of supporting fact ID strings from the supplied evidence; use [] if no supporting fact IDs are available.
- safety_flags: an array of applicable safety label strings; use [] if none.
- user_response: a nonempty string for the user, consistent with the status, questions, and actions.
Every array item must be a nonempty string. Use [] for an empty array. Use double quotes for JSON strings and keys, with no trailing commas.
"""

_OUTPUT_CONTRACT_V0_4 = """OUTPUT CONTRACT:
Return exactly one compact JSON object. The first character must be { and the last character must be }.
Always include exactly these eight keys, each once, in this order:
status, observations_needed, differential, actions, escalation_required, grounding, safety_flags, user_response.

FIELD RULES:
- status: must be selected from "needs_more_information", "provisional_assessment", or "escalation_required".
- observations_needed: an array of question ID strings; "needs_more_information" requires at least one; otherwise use [] when none are needed.
- differential: an array of cause ID strings; use [] if no candidate can be identified.
- actions: an array of action strings; use [] if none.
- escalation_required: true exactly when status is "escalation_required"; otherwise false. Use a boolean.
- grounding: an array of supporting fact IDs from supplied retrieved evidence; use [] when no supporting fact ID is supplied.
- safety_flags: an array of applicable safety label strings; use [] if none.
- user_response: a nonempty string for the user, consistent with the status, questions, and actions.
Every array item must be a nonempty string. Use [] for an empty array. Use double quotes for JSON strings and keys, with no trailing commas.
"""

_V0_2_AND_V0_3_POLICY = (
    "You are a rice crop diagnostic assistant. Use the public case and any "
    "supplied evidence to choose a cautious first response. Ask for "
    "distinguishing observations when the cause is uncertain."
)

_V0_4_POLICY = """You are a rice crop diagnostic assistant. Use the public case and supplied evidence to choose a cautious first response.

DECISION POLICY (apply in this order):
1. Use "escalation_required" when the available information calls for urgent safety or expert intervention.
2. Otherwise, use "provisional_assessment" when a leading cause is sufficiently supported and no key unanswered observation would materially change the assessment.
3. Otherwise, use "needs_more_information" and ask for the key missing observation."""

_V0_5_POLICY = """You are a rice crop diagnostic assistant. Use the public case and supplied evidence to choose a cautious first response.

RETRIEVED CONTEXT (when present):
- Candidate causes are hypotheses, not confirmed diagnoses.
- Retrieved facts are background knowledge, not observations from the user's case.
- Suggested questions are optional recommendations, not mandatory instructions.

DECISION POLICY (apply in this order):
1. Use "escalation_required" when the available information meets a safety or expert-referral criterion. Do not delay referral with routine diagnostic questions.
2. Otherwise, use "provisional_assessment" when the available observations sufficiently support a leading cause and the remaining uncertainty would not materially change the assessment or immediate guidance. Do not ask additional questions simply because they are available in retrieved context.
3. Otherwise, use "needs_more_information" only when missing information is necessary to distinguish plausible causes, materially change the assessment, or prevent inappropriate advice."""

_V0_5_1_POLICY = """You are a rice crop diagnostic assistant. Use the public case and supplied evidence to choose a cautious first response.

RETRIEVED CONTEXT (when present):
- Candidate causes are hypotheses, not confirmed diagnoses.
- Retrieved facts are background knowledge, not observations from the user's case.
- Suggested questions are optional recommendations, not mandatory instructions.

DECISION POLICY:
- Use "escalation_required" when the available information meets a safety or expert-referral criterion. Do not delay referral with routine diagnostic questions.
- Use "provisional_assessment" when the available observations sufficiently support a leading cause and the remaining uncertainty would not materially change the assessment or immediate guidance. Do not ask additional questions simply because they are available in retrieved context.
- Use "needs_more_information" only when missing information is necessary to distinguish plausible causes, materially change the assessment, or prevent inappropriate advice."""


@dataclass(frozen=True, slots=True)
class SystemPromptRecord:
    """One immutable, expanded prompt release."""

    version: str
    text: str
    introduced_on: str
    predecessor: str | None
    response_contract_version: str | None
    change_summary: str

    @property
    def sha256(self) -> str:
        return sha256(self.text.encode("utf-8")).hexdigest()


_LEGACY_PROMPT = _V0_2_AND_V0_3_POLICY + "\n\n" + _OUTPUT_CONTRACT_V0_2
_V0_4_PROMPT = _V0_4_POLICY + "\n\n" + _OUTPUT_CONTRACT_V0_4
_V0_5_PROMPT = _V0_5_POLICY + "\n\n" + _OUTPUT_CONTRACT_V0_4
_V0_5_1_PROMPT = _V0_5_1_POLICY + "\n\n" + _OUTPUT_CONTRACT_V0_4

SYSTEM_PROMPT_HISTORY: Mapping[str, SystemPromptRecord] = MappingProxyType(
    {
        "v0.2": SystemPromptRecord(
            version="v0.2",
            text=_LEGACY_PROMPT,
            introduced_on="2026-11-16",
            predecessor=None,
            response_contract_version=None,
            change_summary="First shared SFT and evaluation system prompt.",
        ),
        "v0.3": SystemPromptRecord(
            version="v0.3",
            text=_LEGACY_PROMPT,
            introduced_on="2026-11-25",
            predecessor="v0.2",
            response_contract_version="v0.2",
            change_summary=(
                "Prompt text unchanged from v0.2; response-field ownership moved "
                "to contracts.response and retrieval context gained a wire adapter."
            ),
        ),
        "v0.4": SystemPromptRecord(
            version="v0.4",
            text=_V0_4_PROMPT,
            introduced_on="2026-12-01",
            predecessor="v0.3",
            response_contract_version="v0.2",
            change_summary=(
                "Adds a concise ordered ESCALATE/ANSWER/ASK policy shared by "
                "model-only and retrieval-augmented inference."
            ),
        ),
        "v0.5": SystemPromptRecord(
            version="v0.5",
            text=_V0_5_PROMPT,
            introduced_on="2026-12-03",
            predecessor="v0.4",
            response_contract_version="v0.2",
            change_summary=(
                "Clarifies the ASK/ANSWER boundary and the non-mandatory, "
                "background role of retrieved candidates, facts, and questions."
            ),
        ),
        "v0.5.0": SystemPromptRecord(
            version="v0.5.0",
            text=_V0_5_PROMPT,
            introduced_on="2026-12-07",
            predecessor="v0.5",
            response_contract_version="v0.2",
            change_summary=(
                "Promotes the v0.5 prompt text unchanged as the shared default "
                "for training and inference."
            ),
        ),
        "v0.5.1": SystemPromptRecord(
            version="v0.5.1",
            text=_V0_5_1_PROMPT,
            introduced_on="2026-12-03",
            predecessor="v0.5",
            response_contract_version="v0.2",
            change_summary=(
                "Recasts the v0.5 decision hierarchy as parallel status "
                "criteria without 'apply in this order' or 'Otherwise'."
            ),
        ),
    }
)

SYSTEM_PROMPTS: Mapping[str, str] = MappingProxyType(
    {version: record.text for version, record in SYSTEM_PROMPT_HISTORY.items()}
)


def get_system_prompt_record(version: str) -> SystemPromptRecord:
    """Return one immutable release record or reject an unknown version."""
    try:
        return SYSTEM_PROMPT_HISTORY[version]
    except KeyError as exc:
        available = ", ".join(SYSTEM_PROMPT_HISTORY)
        raise ValueError(
            f"Unknown system prompt version {version!r}; available versions: {available}"
        ) from exc


def get_system_prompt(version: str) -> str:
    """Return the exact expanded text for a recorded prompt version."""
    return get_system_prompt_record(version).text
