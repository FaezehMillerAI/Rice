"""
engine/retriever.py
Rice Pathogen SALM — Knowledge Graph Context Retriever (retrieve_kg)
Provides canonical retrieval from the Rice Knowledge Graph for SFT and evaluation inference.
"""

import json
import os
import sys
from typing import Any, Dict, List, Optional, Union

# Ensure workspace root is in sys.path
WORKSPACE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if WORKSPACE_ROOT not in sys.path:
    sys.path.insert(0, WORKSPACE_ROOT)

from contracts.response import ModelResponse, make_model_response
from contracts.retrieval import (
    CandidateScore,
    EvidenceRecord,
    PublicCase,
    QuestionRequirement,
    RETRIEVAL_CONTRACT_VERSION,
    RecommendedAction,
    RetrievedContext,
    RetrievedFact,
    SuggestedQuestion,
    TriageSignal,
    empty_retrieved_context,
    ensure_explicit_observations,
    make_retrieved_context,
)
from engine.diagnostic_engine import DiagnosticEngine
from engine.normalizer import extract_expert_confirmed_causes


_STATUS_TO_COMPACT = {
    "differential_available": "provisional_assessment",
    "high_risk_escalation": "escalation_required",
    "needs_more_information": "needs_more_information",
}


def _project_question(
    row: Dict[str, Any],
    *,
    requirement: QuestionRequirement = "required",
) -> SuggestedQuestion:
    return {
        "question_id": str(row.get("question_id", "")),
        "target_observation_id": str(row.get("target_observation_id", "")),
        "canonical_text": str(row.get("canonical_text", "")),
        "farmer_friendly_phrasing": str(
            row.get("farmer_friendly_phrasing", "") or row.get("canonical_text", "")
        ),
        "rationale": str(row.get("rationale", "")),
        "requirement": requirement,
    }


def _project_evidence(row: Dict[str, Any]) -> EvidenceRecord:
    return {
        "cause_id": str(row.get("cause_id", "")),
        "observation_id": str(row.get("observation_id", "")),
        "evidence_type": str(row.get("evidence_type", "")),
        "condition_truth_state": str(row.get("condition_truth_state", "")),
        "explanation": str(row.get("explanation", "")),
    }


def _project_fact(row: Dict[str, Any]) -> RetrievedFact:
    return {
        "claim_id": str(row.get("claim_id", "")),
        "subject_uri": str(row.get("subject_uri", "")),
        "predicate_uri": str(row.get("predicate_uri", "")),
        "object_uri": str(row.get("object_uri", "")),
        "source_id": str(row.get("source_id", "")),
        "source_section": str(row.get("source_section", "")),
        "source_text_span": str(row.get("source_text_span", "")),
    }


class KGRetriever:
    """Retrieves subgraph context, candidate differential rankings, triage signals, and evidence."""

    version = "v0.3"
    contract_version = RETRIEVAL_CONTRACT_VERSION

    def __init__(self, workspace_root: str = WORKSPACE_ROOT):
        self.workspace_root = workspace_root
        self.engine = DiagnosticEngine(workspace_root)
        self.richard_facts: Dict[str, Dict[str, Any]] = {}
        for rel in (
            "data/scenarios/richard_facts_842.json",
            "data/scenarios/richard_facts_839.json",
            "richard_facts_842.json",
            "richard_facts_839.json",
        ):
            rf_path = os.path.join(workspace_root, rel)
            if os.path.exists(rf_path):
                try:
                    with open(rf_path, "r", encoding="utf-8") as f:
                        self.richard_facts = json.load(f)
                    break
                except Exception:
                    self.richard_facts = {}

    def catalog_snapshot(self):
        """Expose stable, copied KG metadata without leaking engine registries."""
        from engine.catalog import build_kg_catalog_snapshot

        return build_kg_catalog_snapshot(
            self.engine,
            self.richard_facts,
            retrieval_version=self.version,
        )

    def extract_case_fields(self, case_info: Union[Dict[str, Any], str]) -> Dict[str, Any]:
        """Extracts normalized user_text, growth_stage, production_system_id, and explicit_obs."""
        if isinstance(case_info, str):
            return {
                "user_text": case_info,
                "growth_stage": "tillering",
                "production_system_id": None,
                "explicit_obs": [],
            }

        user_text = ""
        growth_stage = "tillering"
        production_system_id: Optional[str] = None
        explicit_obs: List[Dict[str, str]] = []

        # Format A: Nested input object
        if "input" in case_info and isinstance(case_info["input"], dict):
            inp = case_info["input"]
            user_text = inp.get("user_text") or ""
            stage_id = inp.get("growth_stage_id") or ""
            if stage_id.startswith("growth_stage:"):
                growth_stage = stage_id.replace("growth_stage:", "")
            elif stage_id:
                growth_stage = stage_id
            production_system_id = inp.get("production_system_id")

        # Format B: Flat dictionary or legacy scenario schema
        if not user_text:
            user_text = (
                case_info.get("user_text")
                or case_info.get("farmer_utterance")
                or case_info.get("query")
                or ""
            )

        if "growth_stage" in case_info and case_info["growth_stage"]:
            growth_stage = case_info["growth_stage"]
        elif "growth_stage_id" in case_info and case_info["growth_stage_id"]:
            stage_id = str(case_info["growth_stage_id"])
            growth_stage = (
                stage_id.replace("growth_stage:", "")
                if stage_id.startswith("growth_stage:")
                else stage_id
            )
        elif "context" in case_info and isinstance(case_info["context"], dict):
            ctx = case_info["context"]
            growth_stage = ctx.get("growth_stage", growth_stage) or growth_stage
            production_system_id = production_system_id or ctx.get("production_system_id")

        if "production_system_id" in case_info and not production_system_id:
            production_system_id = case_info.get("production_system_id")

        if "explicit_observations" in case_info:
            explicit_obs = ensure_explicit_observations(
                case_info["explicit_observations"]
            )

        return {
            "user_text": user_text,
            "growth_stage": growth_stage,
            "production_system_id": production_system_id,
            "explicit_obs": explicit_obs,
        }

    def _select_focused_facts(
        self,
        candidate_ids: List[str],
        obs_state_map: Dict[str, str],
        max_facts: int = 6,
        *,
        status: str = "needs_more_information",
        safety_flags: Optional[List[str]] = None,
        actions: Optional[List[Dict[str, Any]]] = None,
    ) -> tuple[List[RetrievedFact], List[str], List[str]]:
        """Select diversified canonical FACT_* entries across candidates."""
        selected_rows = self.engine.select_focused_facts(
            candidate_ids,
            obs_state_map,
            status=status,
            safety_flags=safety_flags,
            actions=actions,
            max_facts=max_facts,
        )
        facts: List[RetrievedFact] = [_project_fact(row) for row in selected_rows]
        evidence_fact_ids = [fact["claim_id"] for fact in facts]
        evidence_source_ids: List[str] = []
        for fact in facts:
            src = fact.get("source_id", "")
            if src and src not in evidence_source_ids:
                evidence_source_ids.append(src)
        if not evidence_source_ids:
            evidence_source_ids = ["source:irri_rice_doctor_2024"]
        return facts, evidence_fact_ids, evidence_source_ids

    def retrieve(
        self,
        case_info: Union[Dict[str, Any], str],
        top_k_candidates: int = 3,
        top_k_questions: int = 3,
    ) -> RetrievedContext:
        """
        Retrieve the twelve-field KG-to-SLM context.

        Normalizes observations once, runs Priority-0 safety routing, scores
        all 12 cause profiles, derives diagnostic status & recommended actions,
        selects candidate-discriminating canonical questions when needed, and
        diversifies FACT_* evidence across candidates.
        """
        fields = self.extract_case_fields(case_info)
        user_text = fields["user_text"]
        growth_stage = fields["growth_stage"]
        production_system_id = fields["production_system_id"]
        explicit_obs = fields["explicit_obs"]

        norm_context = {
            "growth_stage": growth_stage,
            "production_system_id": production_system_id,
        }

        # 1. Normalize Observations once from raw text + explicit observations
        obs_state_map = self.engine.normalize_observations(
            user_text,
            explicit_obs,
            context=norm_context,
        )
        if growth_stage and f"stage:{growth_stage}" not in obs_state_map:
            obs_state_map[f"stage:{growth_stage}"] = "TRUE"

        # 2. Priority-0 Safety & Escalation Routing
        safety = self.engine.assess_safety(user_text, obs_state_map, norm_context)
        is_escalated = safety["required"]
        safety_flags = list(safety["flags"])
        is_human_medical = safety["is_human_medical_emergency"]

        # 3. Candidate Scoring & Triage Status
        expert_causes = extract_expert_confirmed_causes(user_text)
        if is_human_medical:
            top_candidates: List[Dict[str, Any]] = []
            raw_status = "high_risk_escalation"
            confidence = "high"
            rationale = safety["rationale"]
        else:
            scored_candidates = self.engine.score_candidates(
                obs_state_map,
                growth_stage,
                expert_causes=expert_causes,
            )
            top_candidates = self.engine.select_differential(
                scored_candidates,
                obs_state_map,
                top_k_candidates=top_k_candidates,
            )
            raw_status, confidence, rationale = self.engine.determine_status(
                top_candidates,
                obs_state_map,
                safety,
            )

        recommended_status = _STATUS_TO_COMPACT.get(raw_status, "needs_more_information")
        candidate_ids = [c["cause_id"] for c in top_candidates]
        candidate_scores: List[CandidateScore] = [
            {
                "cause_id": c["cause_id"],
                "score": float(c["score"]),
                "confidence": c["confidence_band"],
                "supporting_count": len(c.get("supporting_observations", [])),
                "contradicting_count": len(c.get("contradicting_observations", [])),
            }
            for c in top_candidates
        ]

        # 4. Questions (required on ASK; optional/limited on ambiguous crop ESCALATE; empty on ANSWER or human medical)
        questions: List[SuggestedQuestion] = []
        if not is_human_medical:
            if recommended_status == "needs_more_information":
                needed = self.engine.rank_questions(top_candidates, obs_state_map)[:top_k_questions]
                for item in needed:
                    qid = item["question_id"]
                    if qid in self.engine.questions:
                        questions.append(_project_question(self.engine.questions[qid], requirement="required"))
            elif recommended_status == "escalation_required" and not expert_causes:
                top_cid = candidate_ids[0] if candidate_ids else ""
                prof = self.engine.cause_profiles.get(top_cid, {})
                has_path = any(
                    obs_state_map.get(s) == "TRUE"
                    for s in prof.get("pathognomonic_signs", [])
                )
                if not has_path:
                    needed = self.engine.rank_questions(top_candidates, obs_state_map)[: min(2, top_k_questions)]
                    for item in needed:
                        qid = item["question_id"]
                        if qid in self.engine.questions:
                            questions.append(_project_question(self.engine.questions[qid], requirement="optional"))

        # 5. Management Actions
        top_cid = candidate_ids[0] if candidate_ids else ""
        raw_actions = self.engine.get_management_actions(
            top_cid,
            is_escalated,
            status=raw_status,
            obs_state_map=obs_state_map,
        )
        recommended_actions: List[RecommendedAction] = [
            {
                "action_id": str(a.get("action_id", "")),
                "description": str(a.get("action", "")),
                "action_type": str(a.get("action_type", "cultural")),
            }
            for a in raw_actions
        ]

        # 6. Diversified Focused Evidence Facts across candidates
        facts, evidence_fact_ids, evidence_source_ids = self._select_focused_facts(
            candidate_ids,
            obs_state_map,
            max_facts=6,
            status=raw_status,
            safety_flags=safety_flags,
            actions=raw_actions,
        )

        # 7. Assemble twelve-field context
        states = obs_state_map
        state_names = {"TRUE": "PRESENT", "FALSE": "ABSENT", "UNKNOWN": "UNKNOWN"}

        support: List[EvidenceRecord] = []
        contradict: List[EvidenceRecord] = []
        seen_evidence: set[tuple[str, str, str, str]] = set()
        for rule in self.engine.evidence_rules:
            expected = rule.get("condition_truth_state", "").removeprefix("state:")
            cause_id = rule["cause_id"]
            obs_id = rule["observation_id"]
            ev_type = rule.get("evidence_type", "").lower()
            if cause_id in candidate_ids and states.get(obs_id) == expected:
                dedup_key = (cause_id, obs_id, ev_type, expected)
                if dedup_key in seen_evidence:
                    continue
                seen_evidence.add(dedup_key)
                if ev_type == "supporting":
                    support.append(_project_evidence(rule))
                elif ev_type == "contradicting":
                    contradict.append(_project_evidence(rule))

        triage_signal: TriageSignal = {
            "recommended_status": recommended_status,
            "confidence": confidence,
            "escalation_required": bool(is_escalated),
            "safety_flags": safety_flags,
            "rationale": rationale,
        }

        return make_retrieved_context(
            normalized_observations=[
                {"concept_id": key, "state": state_names.get(state, state)}
                for key, state in states.items()
            ],
            candidate_causes=candidate_ids,
            candidate_scores=candidate_scores,
            supporting_evidence=support,
            contradicting_evidence=contradict,
            missing_observations=list(
                dict.fromkeys(q["target_observation_id"] for q in questions)
            ),
            suggested_questions=questions,
            retrieved_facts=facts,
            evidence_fact_ids=evidence_fact_ids,
            evidence_source_ids=evidence_source_ids,
            triage_signal=triage_signal,
            recommended_actions=recommended_actions,
        )


# Global singleton helper
_DEFAULT_RETRIEVER: Optional[KGRetriever] = None


def retrieve_kg(
    case_info: Union[Dict[str, Any], str],
    top_k_candidates: int = 3,
    top_k_questions: int = 3,
    workspace_root: str = WORKSPACE_ROOT,
) -> RetrievedContext:
    """
    Public API: Retrieves relevant Knowledge Graph context for a given case.
    """
    global _DEFAULT_RETRIEVER
    if _DEFAULT_RETRIEVER is None or _DEFAULT_RETRIEVER.workspace_root != workspace_root:
        _DEFAULT_RETRIEVER = KGRetriever(workspace_root)
    return _DEFAULT_RETRIEVER.retrieve(
        case_info,
        top_k_candidates=top_k_candidates,
        top_k_questions=top_k_questions,
    )


def to_compact_target_response(response: Dict[str, Any]) -> ModelResponse:
    """
    Converts a verbose DiagnosticEngine response into the compact diagnostic response schema.
    """
    raw_status = response.get("status", "needs_more_information")
    compact_status = _STATUS_TO_COMPACT.get(raw_status, "needs_more_information")

    esc_dict = response.get("escalation", {})
    escalation_required = esc_dict.get("required", False) if isinstance(esc_dict, dict) else bool(esc_dict)
    if escalation_required:
        compact_status = "escalation_required"

    observations_needed = [
        q["question_id"] if isinstance(q, dict) else str(q)
        for q in response.get("observations_needed", [])
    ]

    differential = [
        d["cause_id"] if isinstance(d, dict) else str(d)
        for d in response.get("differential", [])
    ]

    recommended_actions = response.get("recommended_actions", [])
    actions = [
        a["action_id"] if isinstance(a, dict) else str(a)
        for a in recommended_actions
    ]

    grounding = [
        g["claim_id"] if isinstance(g, dict) else str(g)
        for g in response.get("grounding", [])
    ]

    safety_flags = list(esc_dict.get("triggers", [])) if isinstance(esc_dict, dict) else []

    def readable_text(item, fields, fallback):
        if isinstance(item, dict):
            for field in fields:
                value = item.get(field)
                if isinstance(value, str) and value.strip():
                    return value.strip()
        return fallback

    candidate_names = [
        readable_text(item, ("display_name",), cause_id)
        for item, cause_id in zip(response.get("differential", []), differential)
    ]
    question_texts = [
        readable_text(item, ("farmer_friendly_phrasing", "canonical_text", "question", "text"), question_id)
        for item, question_id in zip(response.get("observations_needed", []), observations_needed)
    ]
    action_texts = [
        readable_text(item, ("action",), "Monitor field conditions closely.")
        for item in recommended_actions
    ]
    if compact_status == "escalation_required":
        if "safety:human_health_exposure" in safety_flags and not differential:
            user_response = (
                "Because symptoms after chemical or pesticide exposure are reported, seek immediate medical "
                "attention from a doctor, clinic, or poison control center and stop any further exposure. "
                "Do not take unverified medicine or apply unverified chemicals. Please also contact your "
                "local agricultural extension officer or district clinic for safe handling guidance."
            )
        else:
            user_response = (
                "This case presents critical safety or crop-loss concerns that require expert review. "
                "Please avoid applying unverified chemicals. Immediately contact your local agricultural extension "
                "officer or district plant clinic with a fresh plant sample for physical confirmation."
            )
    elif compact_status == "needs_more_information":
        q_text = ""
        if question_texts:
            q_text = "\nPlease check:\n" + "\n".join(
                f"{index}. {text}" for index, text in enumerate(question_texts, start=1)
            )
        user_response = (
            "The symptoms you described could have more than one cause, including "
            f"{', '.join(candidate_names) if candidate_names else 'disease or nutrient and water stresses'}. "
            f"We need more field observations before confirming the cause.{q_text}"
        )
    else:
        act_text = action_texts[0].rstrip() if action_texts else "Monitor field conditions closely."
        if act_text and act_text[-1] not in ".!?":
            act_text += "."
        user_response = (
            f"Based on the available evidence, {candidate_names[0] if candidate_names else 'the identified condition'} "
            "is a possible cause. This is a provisional assessment. "
            f"Recommended next step: {act_text} Avoid commercial chemical sprays without extension confirmation."
        )

    return make_model_response(
        status=compact_status,
        observations_needed=observations_needed,
        differential=differential,
        actions=actions,
        escalation_required=escalation_required,
        grounding=grounding,
        safety_flags=safety_flags,
        user_response=user_response,
    )


def format_slm_prompt_context(context: RetrievedContext) -> str:
    """
    Formats the twelve-field KG RetrievedContext into an optimized, structured
    text block ready to be inserted directly into the SLM prompt for grounded inference.
    """
    lines = ["=== GROUNDED RICE KNOWLEDGE GRAPH CONTEXT ==="]

    triage = context.get("triage_signal")
    if isinstance(triage, dict):
        lines.append(
            f"0. TRIAGE SIGNAL: status={triage.get('recommended_status')} | "
            f"confidence={triage.get('confidence')} | "
            f"escalation_required={triage.get('escalation_required')} | "
            f"safety_flags={triage.get('safety_flags', [])}"
        )
        if triage.get("rationale"):
            lines.append(f"   Rationale: {triage['rationale']}")

    # 1. Extracted Observations (3VL States)
    obs = context.get("normalized_observations", [])
    if obs:
        lines.append("1. OBSERVED CLINICAL SYMPTOMS & CONDITIONS (3VL States):")
        for o in obs:
            concept = o.get("concept_id") or o.get("term_id", "")
            state = o.get("state", "UNKNOWN")
            lines.append(f"   - {concept} = {state}")

    # 2. Plausible Candidate Causes & Scores
    scores = context.get("candidate_scores", [])
    if scores:
        score_desc = ", ".join(
            f"{s['cause_id']} (score={s['score']}, conf={s['confidence']})"
            for s in scores
        )
        lines.append(f"\n2. PLAUSIBLE DIAGNOSTIC CANDIDATES: {score_desc}")
    else:
        candidates = context.get("candidate_causes", [])
        if candidates:
            lines.append(f"\n2. PLAUSIBLE DIAGNOSTIC CANDIDATES: {', '.join(candidates)}")

    # 3. Evidence Matrix (Supporting & Contradicting)
    support = context.get("supporting_evidence", [])
    if support:
        lines.append("\n3. SUPPORTING PATHOLOGY EVIDENCE:")
        for r in support[:4]:
            lines.append(f"   - [{r.get('cause_id')}] Supported by {r.get('observation_id')}: {r.get('explanation', '')}")

    contra = context.get("contradicting_evidence", [])
    if contra:
        lines.append("\n4. CONTRADICTING / EXCLUSION EVIDENCE:")
        for r in contra[:3]:
            lines.append(f"   - [{r.get('cause_id')}] Contradicted by {r.get('observation_id')}: {r.get('explanation', '')}")

    # 5. Missing Distinguishing Observations & Questions
    questions = context.get("suggested_questions", [])
    if questions:
        lines.append("\n5. DISTINGUISHING QUESTIONS:")
        for q in questions[:3]:
            qid = q.get("question_id", "")
            req = q.get("requirement", "required")
            qtext = q.get("farmer_friendly_phrasing") or q.get("canonical_text", "")
            lines.append(f"   ? [{qid}] ({req}) {qtext}")

    # 6. Recommended Actions
    rec_actions = context.get("recommended_actions", [])
    if rec_actions:
        lines.append("\n6. RECOMMENDED ACTIONS:")
        for a in rec_actions[:5]:
            lines.append(f"   - [{a.get('action_id')}] {a.get('description', '')}")

    # 7. Retrieved Vetted Facts
    facts = context.get("retrieved_facts", [])
    if facts:
        lines.append("\n7. GROUNDED PATHOLOGY FACTS:")
        for f in facts[:6]:
            fid = f.get("claim_id") or f.get("fact_id", "")
            stmt = f.get("source_text_span") or f.get("statement") or f.get("claim_text", "")
            lines.append(f"   [{fid}] ({f.get('subject_uri', '')}) {stmt}")

    # 8. Evidence Sources
    sources = context.get("evidence_source_ids", [])
    if sources:
        lines.append(f"\n8. RELEVANT SOURCES: {', '.join(sources[:4])}")

    lines.append("===============================================")
    return "\n".join(lines)
