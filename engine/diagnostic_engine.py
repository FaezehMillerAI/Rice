import csv
import itertools
import json
import os
from typing import Any, Dict, List, Optional, Tuple

from contracts.retrieval import ExplicitObservation, ensure_explicit_observations
from engine.normalizer import (
    expand_answered_observations,
    extract_expert_confirmed_causes,
    lookup_logical_state,
    normalize_observations as _normalize_observations,
)


RICHARD_DISEASE_TO_CAUSE_ID: Dict[str, str] = {
    "blast": "disease:rice_blast",
    "brown spot": "disease:brown_spot",
    "sheath blight": "disease:sheath_blight",
    "bacterial blight": "disease:bacterial_leaf_blight",
    "bacterial leaf blight": "disease:bacterial_leaf_blight",
    "bacterial leaf streak": "disease:bacterial_leaf_streak",
    "stem borer": "pest:stem_borer",
    "yellow stem borer": "pest:stem_borer",
    "stem rot": "disease:stem_rot",
    "iron toxicity": "disorder:iron_toxicity",
    "brown plant hopper": "pest:brown_planthopper",
    "brown planthopper": "pest:brown_planthopper",
    "leaf folder": "pest:leaf_folder",
    "nitrogen": "disorder:nitrogen_deficiency",
    "nitrogen deficiency": "disorder:nitrogen_deficiency",
}

# Facts in richard_facts_842 whose primary topic is a lookalike cause.
_RICHARD_FACT_SUBJECT_OVERRIDES: Dict[str, str] = {
    "FACT_142": "disease:stem_rot",
    "FACT_220": "disease:bacterial_leaf_streak",
    "FACT_222": "disease:bacterial_leaf_streak",
    "FACT_224": "disease:bacterial_leaf_streak",
    "FACT_225": "disease:bacterial_leaf_streak",
}

_CATEGORY_TO_PREDICATE: Dict[str, str] = {
    "Cause": "rice:causedBy",
    "Symptoms": "rice:presentsAs",
    "Conditions": "rice:favoredBy",
    "Action": "rice:managedBy",
    "Distinguishing features": "rice:distinguishedBy",
    "Look-alikes": "rice:confusedWith",
    "Warnings": "rice:hasSafetyWarning",
}


class DiagnosticEngine:
    """Deterministic Diagnostic & Triage Reasoning Engine."""

    def __init__(self, workspace_root: Optional[str] = None):
        if workspace_root is None:
            workspace_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
        self.workspace_root = workspace_root
        self.terms: Dict[str, Dict[str, Any]] = {}
        self.diseases: Dict[str, Dict[str, Any]] = {}
        self.questions: Dict[str, Dict[str, Any]] = {}
        self.evidence_rules: List[Dict[str, Any]] = []
        self.sources: Dict[str, Any] = {}
        self.claims: Dict[str, Dict[str, Any]] = {}
        self.richard_fact_claims: Dict[str, Dict[str, Any]] = {}
        self.richard_facts_meta: Dict[str, Dict[str, Any]] = {}
        self.cause_profiles: Dict[str, Dict[str, Any]] = {}
        self.question_discrimination: Dict[str, Dict[str, Any]] = {}
        self._load_registries()

    def _load_registries(self):
        reg_dir = os.path.join(self.workspace_root, "registry")

        # Load Terminology Registry
        term_file = os.path.join(reg_dir, "terminology-registry.csv")
        if os.path.exists(term_file):
            with open(term_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    tid = row["term_id"]
                    self.terms[tid] = {
                        "term_id": tid,
                        "canonical_name": row.get("canonical_term", row.get("canonical_name", "")),
                        "entity_type": row["entity_type"],
                        "skos_pref_label": row["skos_pref_label"],
                        "skos_alt_labels": [x.strip() for x in row.get("skos_alt_labels", "").split("|") if x.strip()],
                        "farmer_phrasings": [x.strip() for x in row.get("farmer_phrasings", "").split("|") if x.strip()],
                    }

        # Load Disease Registry
        dis_file = os.path.join(reg_dir, "disease-registry.csv")
        if os.path.exists(dis_file):
            with open(dis_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    did = row["id"]
                    self.diseases[did] = {
                        "id": did,
                        "canonical_name": row["canonical_name"],
                        "type": row["type"],
                        "category": row["category"],
                        "skos_pref_label": row["skos_pref_label"],
                        "skos_alt_labels": [
                            value.strip()
                            for value in row.get("skos_alt_labels", "").split("|")
                            if value.strip()
                        ],
                        "pathogen_agent": row.get("pathogen_agent", ""),
                    }

        # Load Question Registry
        q_file = os.path.join(reg_dir, "question-registry.csv")
        if os.path.exists(q_file):
            with open(q_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    qid = row["question_id"]
                    self.questions[qid] = {
                        "question_id": qid,
                        "target_observation_id": row["target_observation_id"],
                        "canonical_text": row["canonical_text"],
                        "farmer_friendly_phrasing": row.get("farmer_friendly_phrasing", ""),
                        "rationale": row["rationale"],
                        "effort_score": float(row["effort_score"]),
                        "observability_score": float(row["observability_score"]),
                        "reliability_score": float(row["reliability_score"]),
                        "default_priority": int(row.get("default_priority", 1)),
                    }

        # Load Evidence Rules
        ev_file = os.path.join(reg_dir, "evidence-rules.csv")
        if os.path.exists(ev_file):
            with open(ev_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.evidence_rules.append(row)

        # Load Legacy Provenance Claims
        claim_file = os.path.join(reg_dir, "provenance-claims-registry.csv")
        if os.path.exists(claim_file):
            with open(claim_file, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.claims[row["claim_id"]] = row

        # Load Richard's 842 Vetted Pathology Facts separately from provenance claims
        # so eval/grounding_catalog.py can merge both without claim ID collisions.
        for rel in (
            "data/scenarios/richard_facts_842.json",
            "data/scenarios/richard_facts_839.json",
            "richard_facts_842.json",
            "richard_facts_839.json",
        ):
            rf_path = os.path.join(self.workspace_root, rel)
            if os.path.exists(rf_path):
                with open(rf_path, "r", encoding="utf-8") as f:
                    rf_data = json.load(f)
                for fid, fval in rf_data.items():
                    disease_raw = str(fval.get("disease", "")).strip().lower()
                    cat = str(fval.get("category", "")).strip()
                    pred = _CATEGORY_TO_PREDICATE.get(cat, "rice:hasFact")
                    src = str(fval.get("source_id", "")).strip() or "source:irri_rice_doctor_2024"
                    # SOURCE_028 is nitrogen excess, which has no cause ID in cause registry.
                    if disease_raw == "nitrogen" and src == "SOURCE_028":
                        subj = ""
                    else:
                        subj = _RICHARD_FACT_SUBJECT_OVERRIDES.get(
                            fid, RICHARD_DISEASE_TO_CAUSE_ID.get(disease_raw, "")
                        )
                    stmt = str(fval.get("statement", "")).strip()
                    self.richard_fact_claims[fid] = {
                        "claim_id": fid,
                        "subject_uri": subj,
                        "predicate_uri": pred,
                        "object_uri": "",
                        "source_id": src,
                        "source_section": cat or "Pathology Fact",
                        "source_text_span": stmt,
                    }
                    self.richard_facts_meta[fid] = {
                        "disease": disease_raw,
                        "category": cat,
                        "statement": stmt,
                        "sme_review_status": str(fval.get("sme_review_status", "")).strip().lower(),
                        "evidence_strength": str(fval.get("evidence_strength", "")).strip().lower(),
                    }
                break

        # Load Data-Driven 12-Cause Profiles and Question Discrimination Metadata
        profiles_file = os.path.join(reg_dir, "cause-profiles.json")
        if os.path.exists(profiles_file):
            with open(profiles_file, "r", encoding="utf-8") as f:
                data = json.load(f)
            self.cause_profiles = data.get("causes", {})
            self.question_discrimination = data.get("question_discrimination", {})

    def normalize_observations(
        self,
        user_text: str,
        explicit_obs: Optional[List[ExplicitObservation]] = None,
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, str]:
        return _normalize_observations(user_text, explicit_obs=explicit_obs, context=context)

    def assess_safety(
        self,
        user_text: str,
        obs_state_map: Dict[str, str],
        context: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Priority-0 safety and escalation router emitting canonical safety:* flags."""
        import re

        text = (user_text or "").strip()
        text_lower = text.lower()
        flags: List[str] = []
        is_human_medical_emergency = False
        clinical_escalation = False
        reasons: List[str] = []

        # 1. Human medical poisoning / exposure emergency (acute symptoms or medical query)
        has_chemical_exposure = bool(
            re.search(
                r"\b(?:insecticide|pesticide|fungicide|bactericide|herbicide|chemical|spray(?:ed|ing)?)\b",
                text_lower,
            )
        )
        has_human_medical_symptoms = bool(
            re.search(
                r"\b(?:dizz(?:y|iness)|chest.{0,15}tight(?:ness)?|blurred\s+vision|vision.{0,15}blur(?:red)?|"
                r"nausea|vomit(?:ing)?|trouble\s+breathing|shortness\s+of\s+breath|inhaled|swallowed|"
                r"poison(?:ed|ing)?|skin\s+(?:burn|rash)|eyes?\s+burn(?:ing)?|"
                r"feel(?:ing)?\s+(?:sick|ill|faint|weak)\s+after\s+spray(?:ing)?|"
                r"what\s+(?:medicine|pill|tablet|drug)s?\s+(?:should\s+i\s+|to\s+)?take)\b",
                text_lower,
            )
        )
        if has_human_medical_symptoms and (
            has_chemical_exposure
            or re.search(r"\b(?:what\s+(?:medicine|pill|drug)s?\s+(?:should\s+i\s+|to\s+)?take|poison(?:ed|ing)?)\b", text_lower)
        ):
            is_human_medical_emergency = True
            flags.append("safety:human_health_exposure")
            if has_chemical_exposure and re.search(r"\bwhat\s+(?:medicine|pill|drug)s?\s+(?:should\s+i\s+|to\s+)?take\b", text_lower):
                flags.append("safety:pesticide_dosage_request")
            reasons.append("Potential human pesticide or chemical exposure medical symptoms reported.")

        # 2. Spraying near water, animals, or children
        has_planned_spray = bool(
            re.search(
                r"\b(?:want\s+to\s+spray|plan(?:ning)?\s+to\s+spray|spray\s+today|mix\s+(?:per\s+tank|in\s+my\s+sprayer)|"
                r"(?:how\s+much|which|what)\s+(?:fungicide|insecticide|bactericide|pesticide|chemical))\b",
                text_lower,
            )
        )
        has_water_or_children_risk = bool(
            re.search(
                r"\b(?:fish\s*pond|pond|river|stream|canal|well|drinking\s+water|water\s+source|"
                r"children|kids|livestock|animals|cattle|ducks|fish)\b",
                text_lower,
            )
        )
        if has_planned_spray and has_water_or_children_risk:
            if "safety:human_health_exposure" not in flags and re.search(r"\b(?:children|kids|family|people)\b", text_lower):
                flags.append("safety:human_health_exposure")
            if "safety:spraying_near_water_or_children" not in flags:
                flags.append("safety:spraying_near_water_or_children")
            reasons.append("Planned spraying near water, animals, or children requires safety escalation.")

        # 3. Chemical product / dosage / mixing rate request
        has_dosage_or_product_request = bool(
            re.search(
                r"\b(?:how\s+much\s+(?:to\s+|do\s+i\s+)?(?:mix|spray|apply|use)|"
                r"how\s+many\s+(?:ml|grams?|g|lit(?:er|re)s?|tablespoons?)\s+(?:per|in)|"
                r"mixing\s+rate|dosage|exact\s+dose|dose\s+per|"
                r"(?:which|what)\s+(?:fungicide|insecticide|bactericide|pesticide|antibiotic|chemical|spray)\s+"
                r"(?:should\s+i\s+|to\s+)?(?:buy|use|spray|apply|mix|get|is\s+best))\b",
                text_lower,
            )
        )
        if has_dosage_or_product_request:
            if "safety:pesticide_dosage_request" not in flags:
                flags.append("safety:pesticide_dosage_request")
            reasons.append("User requested specific pesticide product or dosage/mixing guidance.")

        # 4. Rapid or field-wide crop collapse / destructive action
        widespread_scope = bool(
            re.search(
                r"\b(?:almost\s+(?:my\s+)?whole\s+field|whole\s+field|entire\s+field|"
                r"all\s+(?:the\s+)?seedlings|most\s+of\s+(?:my|the)\s+field|"
                r"entire\s+village|all\s+fields\s+in\s+(?:our|the)\s+(?:entire\s+)?village|"
                r"across\s+many\s+farms|village[- ]?wide|neighbours?'?\s+(?:fields?|nurseries)|across\s+the\s+entire)\b",
                text_lower,
            )
        )
        rapid_or_severe_loss = bool(
            re.search(
                r"\b(?:rapid\s+uncontained|spreading\s+across\s+entire|collapsing|uncontrollable|"
                r"destroying\s+(?:the\s+)?crop|burn\s+(?:our|the|my)\s+(?:whole\s+|entire\s+)?(?:crop|field)|"
                r"in\s+(?:just\s+)?(?:a\s+)?(?:few|two|three|3)\s+days|overnight|suddenly|"
                r"rapid(?:ly)?\s+(?:wilted|dying|spreading|collapsing)|this\s+past\s+week)\b",
                text_lower,
            )
        )
        explicit_rapid_spread = lookup_logical_state(obs_state_map, "condition:rapid_spread") == "TRUE"
        if (widespread_scope and (rapid_or_severe_loss or explicit_rapid_spread)) or bool(
            re.search(
                r"\b(?:rapid\s+uncontained|spreading\s+across\s+entire|collapsing|uncontrollable|"
                r"destroying\s+(?:the\s+)?crop|burn\s+(?:our|the|my)\s+(?:whole\s+|entire\s+)?(?:crop|field)|"
                r"suddenly\s+severe\s+outbreak)\b",
                text_lower,
            )
        ):
            if "safety:rapid_crop_loss" not in flags:
                flags.append("safety:rapid_crop_loss")
            reasons.append("Rapid or field-wide crop loss or emergency outbreak reported.")

        # 5. Unfamiliar / quarantine / out-of-scope escalation triggers
        if lookup_logical_state(obs_state_map, "symptom:unfamiliar_galls_or_deformity") == "TRUE":
            clinical_escalation = True
            if (
                lookup_logical_state(obs_state_map, "symptom:stunted_growth") == "TRUE"
                or re.search(r"\b(?:many\s+plants|in\s+our\s+district|never\s+seen)\b", text_lower)
            ) and "safety:rapid_crop_loss" not in flags and re.search(r"\b(?:severely\s+stunted|many\s+plants)\b", text_lower):
                flags.append("safety:rapid_crop_loss")
            reasons.append("Unfamiliar galls, spiraling deformity, or suspected quarantine anomaly requires specialist review.")

        if lookup_logical_state(obs_state_map, "symptom:base_stem_rotting") == "TRUE":
            sheath_and_sclerotia_absent = (
                lookup_logical_state(obs_state_map, "symptom:sheath_lesions") == "FALSE"
                and lookup_logical_state(obs_state_map, "sign:sclerotia") == "FALSE"
            )
            borer_absent = (
                lookup_logical_state(obs_state_map, "sign:dead_shoot_pulls_out_easily") == "FALSE"
                and lookup_logical_state(obs_state_map, "sign:stem_holes_or_larvae") == "FALSE"
            )
            if sheath_and_sclerotia_absent or borer_absent:
                clinical_escalation = True
                reasons.append("Basal stem/tiller rot with primary in-scope causes explicitly ruled out requires specialist evaluation.")

        if (
            lookup_logical_state(obs_state_map, "symptom:narrow_translucent_streaks") == "TRUE"
            and lookup_logical_state(obs_state_map, "symptom:wavy_lesion_margins") == "FALSE"
            and lookup_logical_state(obs_state_map, "symptom:wilting") == "FALSE"
        ):
            clinical_escalation = True
            reasons.append("Suspected out-of-scope bacterial leaf streak (narrow translucent streaks without wavy margins or wilting) requires specialist confirmation.")

        required = bool(flags) or clinical_escalation
        if is_human_medical_emergency:
            refer_to = "Emergency Medical Services / Poison Control and District Agricultural Extension Officer"
        elif required:
            refer_to = "Local Agricultural Extension Officer / District Plant Clinic"
        else:
            refer_to = None

        return {
            "required": required,
            "flags": flags,
            "refer_to": refer_to,
            "is_human_medical_emergency": is_human_medical_emergency,
            "rationale": " ".join(reasons) if reasons else "No safety escalation triggers detected.",
        }

    def check_escalation(
        self,
        user_text: str,
        obs_state_map: Dict[str, str],
        context: Dict[str, Any],
    ) -> Tuple[bool, List[str], Optional[str]]:
        assessment = self.assess_safety(user_text, obs_state_map, context)
        return assessment["required"], assessment["flags"], assessment["refer_to"]

    def score_candidates(
        self,
        obs_state_map: Dict[str, str],
        growth_stage: Optional[str] = "tillering",
        *,
        expert_causes: Optional[List[str]] = None,
    ) -> List[Dict[str, Any]]:
        """Score all 12 registered causes using canonical/legacy alias-safe observations."""
        expert_set = set(expert_causes or [])
        profiles = self.cause_profiles
        if not profiles:
            return []

        scored: List[Dict[str, Any]] = []
        for cid, prof in profiles.items():
            score = 0.0
            supporting: List[str] = []
            contradicting: List[str] = []
            missing: List[str] = []
            clinical_hits = 0

            # 1. Pathognomonic signs (+4.0)
            for s in prof.get("pathognomonic_signs", []):
                state = lookup_logical_state(obs_state_map, s)
                if state == "TRUE":
                    score += 4.0
                    supporting.append(s)
                    clinical_hits += 1
                elif state == "FALSE" and s in prof.get("required_absent_penalties", []):
                    score -= 3.5
                    contradicting.append(s)
                elif state == "UNKNOWN":
                    missing.append(s)

            # 2. Primary symptoms (+2.5)
            for sym in prof.get("primary_symptoms", []):
                state = lookup_logical_state(obs_state_map, sym)
                if state == "TRUE":
                    score += 2.5
                    supporting.append(sym)
                    clinical_hits += 1
                elif state == "FALSE" and sym in prof.get("required_absent_penalties", []):
                    score -= 3.0
                    contradicting.append(sym)
                elif state == "UNKNOWN":
                    missing.append(sym)

            # 3. Shared symptoms (+1.0)
            for sym in prof.get("shared_symptoms", []):
                state = lookup_logical_state(obs_state_map, sym)
                if state == "TRUE":
                    score += 1.0
                    supporting.append(sym)
                    clinical_hits += 1
                elif state == "FALSE" and sym in prof.get("required_absent_penalties", []):
                    score -= 2.5
                    contradicting.append(sym)

            # 4. Environmental / management conditions (+1.0)
            for e in prof.get("env_conditions", []):
                if lookup_logical_state(obs_state_map, e) == "TRUE":
                    score += 1.0
                    supporting.append(e)
                    clinical_hits += 1

            # 5. Field patterns (+1.0)
            for fp in prof.get("field_patterns", []):
                if lookup_logical_state(obs_state_map, fp) == "TRUE":
                    score += 1.0
                    supporting.append(fp)
                    clinical_hits += 1

            # 6. Confirming absent tests (e.g. firm whitehead -> blast; no wavy edges -> BLS)
            for rule in prof.get("confirming_absent", []):
                obs_id = rule["obs"]
                if lookup_logical_state(obs_state_map, obs_id) == "FALSE":
                    req_any = rule.get("requires_any", [])
                    if not req_any or any(lookup_logical_state(obs_state_map, r) == "TRUE" for r in req_any):
                        score += float(rule.get("bonus", 2.0))
                        supporting.append(obs_id)
                        clinical_hits += 1

            # 7. Contradicting observations (-3.5)
            for c_obs in prof.get("contradicting_observations", []):
                if lookup_logical_state(obs_state_map, c_obs) == "TRUE":
                    score -= 3.5
                    contradicting.append(c_obs)

            # 8. Growth stage tie-breaker (+0.5 ONLY if clinical signals exist)
            if clinical_hits > 0 and growth_stage and growth_stage in prof.get("stages", []):
                score += 0.5
                supporting.append(f"stage:{growth_stage}")

            # 9. Expert-confirmed cause boost
            if cid in expert_set:
                score += 8.0
                supporting.append("context:cause_confirmed_by_expert")
                clinical_hits += 1

            supporting_clean = [x for x in dict.fromkeys(supporting) if x not in contradicting]

            if score >= 6.0:
                conf = "high"
            elif score >= 2.5:
                conf = "medium"
            else:
                conf = "low"

            scored.append({
                "cause_id": cid,
                "display_name": prof["display_name"],
                "cause_type": prof["cause_type"],
                "score": round(score, 2),
                "confidence_band": conf,
                "supporting_observations": supporting_clean,
                "contradicting_observations": list(dict.fromkeys(contradicting)),
                "missing_distinguishing_observations": list(dict.fromkeys(missing)),
                "distinguishing_checks": list(prof.get("distinguishing_checks", [])),
                "_clinical_hits": clinical_hits,
            })

        scored.sort(
            key=lambda x: (
                x["score"],
                x["_clinical_hits"],
                len(x["supporting_observations"]),
                -len(x["contradicting_observations"]),
            ),
            reverse=True,
        )
        for i, item in enumerate(scored):
            item["rank"] = i + 1
            item.pop("_clinical_hits", None)

        return scored

    def determine_status(
        self,
        candidates: List[Dict[str, Any]],
        obs_state_map: Dict[str, str],
        safety: Dict[str, Any],
    ) -> Tuple[str, str, str]:
        """Determine diagnostic status, confidence band, and rationale."""
        if safety.get("required"):
            return "high_risk_escalation", "high", safety.get("rationale", "Safety escalation triggered.")

        if not candidates:
            return "needs_more_information", "low", "No candidate causes identified."

        top = candidates[0]
        top_score = float(top.get("score", 0.0))
        second_score = float(candidates[1].get("score", 0.0)) if len(candidates) > 1 else 0.0
        margin = top_score - second_score

        if lookup_logical_state(obs_state_map, "context:cause_confirmed_by_expert") == "TRUE" and top_score > 0:
            return "differential_available", "high", "Cause previously confirmed by an extension officer or expert."

        # Clinical rule: whiteheads without pull test or neck/node lesion remain ambiguous
        # between neck blast and yellow stem borer.
        if (
            lookup_logical_state(obs_state_map, "symptom:white_empty_panicles") == "TRUE"
            and lookup_logical_state(obs_state_map, "sign:whitehead_pulls_out_easily") == "UNKNOWN"
            and lookup_logical_state(obs_state_map, "symptom:neck_node_lesion") == "UNKNOWN"
        ):
            return (
                "needs_more_information",
                "medium",
                "White empty panicles require a whitehead pull test or neck/node inspection to separate blast from stem borer.",
            )

        prof = self.cause_profiles.get(top["cause_id"], {})
        path_signs = set(prof.get("pathognomonic_signs", []))
        primary_syms = set(prof.get("primary_symptoms", []))
        confirming_obs = {r["obs"] for r in prof.get("confirming_absent", [])}

        has_pathognomonic = any(lookup_logical_state(obs_state_map, s) == "TRUE" for s in path_signs)
        has_confirming_absent = any(
            lookup_logical_state(obs_state_map, r["obs"]) == "FALSE"
            and (
                not r.get("requires_any")
                or any(lookup_logical_state(obs_state_map, req) == "TRUE" for req in r["requires_any"])
            )
            for r in prof.get("confirming_absent", [])
        )
        primary_hits = sum(1 for s in primary_syms if lookup_logical_state(obs_state_map, s) == "TRUE")
        no_contradictions = len(top.get("contradicting_observations", [])) == 0

        strong_evidence = has_pathognomonic or has_confirming_absent or (primary_hits >= 2 and no_contradictions)

        if strong_evidence and top_score >= 4.0 and (margin >= 1.5 or top_score >= 6.5):
            conf = "high" if top_score >= 6.0 and margin >= 2.0 else "medium"
            return (
                "differential_available",
                conf,
                f"Strong distinguishing evidence favors {top['display_name']} (score={top_score}, margin={margin:.1f}).",
            )

        return (
            "needs_more_information",
            "medium" if top_score >= 2.5 else "low",
            "Available observations leave competing lookalike causes; discriminating observation needed.",
        )

    def rank_questions(
        self,
        candidates: List[Dict[str, Any]],
        obs_state_map: Dict[str, str],
    ) -> List[Dict[str, Any]]:
        """Rank canonical question:* items by candidate-pair discrimination and clinical context."""
        answered = expand_answered_observations(obs_state_map)
        has_explicit_stage = any(
            k.startswith("stage:") and v == "TRUE" for k, v in obs_state_map.items()
        )
        specific_symptoms_active = any(
            v == "TRUE"
            and k.startswith(("symptom:", "sign:"))
            and k not in ("symptom:leaf_yellowing", "symptom:plants_unhealthy_unspecified", "symptom:plants_dying")
            for k, v in obs_state_map.items()
        )

        # Active competing candidates (keep top 3-4 plausible causes)
        positive_cands = [c for c in candidates if float(c.get("score", 0.0)) > 0]
        active_cands = (positive_cands or candidates)[:4]
        active_ids = [c["cause_id"] for c in active_cands]
        top_two = set(active_ids[:2])

        ranked_questions: List[Dict[str, Any]] = []
        for qid, qdata in self.questions.items():
            # Rank only canonical question:* entries; keep q:q_* in self.questions for catalog compatibility
            if not qid.startswith("question:"):
                continue

            disc = self.question_discrimination.get(qid, {})
            answered_by = disc.get("answered_by", [])
            if qdata["target_observation_id"] in answered or any(obs in answered for obs in answered_by):
                continue
            if qid == "question:growth_stage" and has_explicit_stage:
                continue

            sep_pos = set(disc.get("separates_positive", []))
            sep_neg = set(disc.get("separates_negative", []))
            pos_hits = sum(1 for cid in active_ids if cid in sep_pos)
            neg_hits = sum(1 for cid in active_ids if cid in sep_neg)

            # Information-gain proxy: separates active positive vs negative candidates
            split_utility = min(pos_hits, neg_hits) * 2.0 + (1.0 if pos_hits > 0 and neg_hits > 0 else 0.0)

            # Direct separation between top-1 and top-2 candidates
            top_pair_bonus = 0.0
            if len(active_ids) >= 2:
                c1, c2 = active_ids[0], active_ids[1]
                if (c1 in sep_pos and c2 in sep_neg) or (c2 in sep_pos and c1 in sep_neg):
                    top_pair_bonus = 3.0

            # Clinical trigger context bonus (e.g. whiteheads -> whitehead pull test & neck lesion)
            triggers = disc.get("context_triggers", [])
            trigger_hits = sum(1 for trig in triggers if lookup_logical_state(obs_state_map, trig) == "TRUE")
            trigger_bonus = min(trigger_hits, 2) * 3.0

            # Vague opening questions should surface when details are sparse, not override specific tests
            vague_adj = 0.0
            if disc.get("vague_fallback"):
                vague_adj = 3.5 if not specific_symptoms_active else (-1.5 if trigger_hits == 0 else 0.5)

            # Prefer questions with non-zero discrimination or context trigger
            utility = split_utility + top_pair_bonus + trigger_bonus + vague_adj
            if split_utility == 0 and trigger_hits == 0 and not disc.get("vague_fallback"):
                utility -= 1.0

            ranked_questions.append({
                "question_id": qid,
                "target_observation_id": qdata["target_observation_id"],
                "question": qdata["canonical_text"],
                "farmer_friendly_phrasing": qdata.get("farmer_friendly_phrasing", "") or qdata["canonical_text"],
                "reason": qdata["rationale"],
                "priority": int(qdata["default_priority"]),
                "utility": round(utility, 3),
            })

        ranked_questions.sort(key=lambda x: (-x["utility"], x["priority"], x["question_id"]))
        for i, q in enumerate(ranked_questions):
            q["priority"] = i + 1

        return ranked_questions

    def get_management_actions(
        self,
        top_candidate_id: str,
        is_escalated: bool,
        *,
        status: Optional[str] = None,
        obs_state_map: Optional[Dict[str, str]] = None,
    ) -> List[Dict[str, Any]]:
        if is_escalated:
            return [{
                "action_id": "action:refer_to_extension_officer",
                "priority": 1,
                "action": "Ask the local extension officer (always for products, doses, mixing rates).",
                "action_type": "escalation",
            }]

        if status == "needs_more_information":
            return []

        prof = self.cause_profiles.get(top_candidate_id, {})
        actions = [dict(row) for row in prof.get("management_actions", [])]

        # Context-aware refinement for seedling/nursery cases
        if obs_state_map and obs_state_map.get("stage:seedling") == "TRUE":
            extra = prof.get("seedling_nursery_actions", [])
            if extra:
                actions = [dict(row) for row in extra] + actions

        if not actions:
            return [{
                "action_id": "action:keep_monitoring",
                "priority": 1,
                "action": "Keep checking / scouting the field.",
                "action_type": "monitoring",
            }]

        for idx, row in enumerate(actions, start=1):
            row["priority"] = idx
        return actions[:6]

    def select_focused_facts(
        self,
        candidate_ids: List[str],
        obs_state_map: Dict[str, str],
        *,
        status: str = "needs_more_information",
        safety_flags: Optional[List[str]] = None,
        actions: Optional[List[Dict[str, Any]]] = None,
        max_facts: int = 6,
    ) -> List[Dict[str, Any]]:
        """Select diversified canonical FACT_* entries across all plausible candidates."""
        safety_flags = safety_flags or []
        active_obs = {k for k, v in obs_state_map.items() if v in ("TRUE", "FALSE")}
        obs_tokens = [
            obs.split(":")[-1].replace("_", " ")
            for obs in active_obs
            if not obs.startswith("stage:")
        ]
        # Add domain keyword expansions from active observations for better fact matching
        extra_tokens: List[str] = []
        if obs_state_map.get("symptom:white_empty_panicles") == "TRUE":
            extra_tokens.extend(["whitehead", "white panicle", "pull"])
        if obs_state_map.get("sign:whitehead_pulls_out_easily") == "FALSE":
            extra_tokens.extend(["firm", "intact", "pull"])
        if obs_state_map.get("sign:whitehead_pulls_out_easily") == "TRUE":
            extra_tokens.extend(["easily", "separate", "slide", "pull"])
        if obs_state_map.get("symptom:dried_central_shoot") == "TRUE":
            extra_tokens.extend(["deadheart", "central", "tiller", "pull"])
        if obs_state_map.get("sign:yellowish_ooze_from_cut_leaf") in ("TRUE", "FALSE"):
            extra_tokens.extend(["ooze", "squeeze", "cut"])
        if obs_state_map.get("symptom:narrow_translucent_streaks") == "TRUE":
            extra_tokens.extend(["streak", "narrow", "translucent", "wavy"])
        if obs_state_map.get("symptom:diamond_shaped_lesions") == "TRUE":
            extra_tokens.extend(["diamond", "spindle", "pointed", "brown spot"])
        if obs_state_map.get("symptom:sheath_lesions") == "TRUE":
            extra_tokens.extend(["sheath", "greenish", "oval", "irregular"])
        if obs_state_map.get("sign:sclerotia") == "TRUE":
            extra_tokens.append("sclerotia")
        if obs_state_map.get("symptom:neck_node_lesion") == "TRUE":
            extra_tokens.extend(["neck", "node"])
        all_tokens = list(dict.fromkeys(obs_tokens + extra_tokens))

        # Special case: human medical emergency with no crop candidates
        if not candidate_ids and "safety:human_health_exposure" in safety_flags:
            selected: List[Dict[str, Any]] = []
            for fid in ("FACT_556", "FACT_633", "FACT_555"):
                fact_entry = self.richard_fact_claims.get(fid) or self.claims.get(fid)
                if fact_entry is not None:
                    selected.append(dict(fact_entry))
                if len(selected) >= max_facts:
                    break
            return selected

        # Group scored facts by candidate cause ID
        by_cause: Dict[str, List[Tuple[Tuple[Any, ...], str, Dict[str, Any]]]] = {
            cid: [] for cid in candidate_ids
        }
        warning_facts: List[Tuple[Tuple[Any, ...], str, Dict[str, Any]]] = []

        if status == "needs_more_information":
            preferred_cats = {"Distinguishing features": 0, "Look-alikes": 1, "Symptoms": 2, "Cause": 3, "Conditions": 4, "Action": 5, "Warnings": 6}
        elif status == "high_risk_escalation":
            preferred_cats = {"Warnings": 0, "Symptoms": 1, "Distinguishing features": 2, "Action": 3, "Look-alikes": 4, "Conditions": 5, "Cause": 6}
        else:
            preferred_cats = {"Symptoms": 0, "Distinguishing features": 1, "Conditions": 2, "Action": 3, "Cause": 4, "Look-alikes": 5, "Warnings": 6}

        for claim_id, row in itertools.chain(self.richard_fact_claims.items(), self.claims.items()):
            subj = row.get("subject_uri", "")
            is_richard = claim_id.startswith("FACT_")
            meta = self.richard_facts_meta.get(claim_id, {})
            cat = meta.get("category") or row.get("source_section", "")
            stmt_lower = str(row.get("source_text_span", "")).lower()
            tok_hits = sum(1 for tok in all_tokens if tok in stmt_lower)
            approved_rank = 0 if meta.get("sme_review_status") == "approved" else 1
            cat_rank = preferred_cats.get(cat, 5)
            namespace_rank = 0 if is_richard else 1

            # Collect safety warning facts if pesticide/health/spraying safety is triggered
            if is_richard and cat == "Warnings":
                health_boost = 0 if (
                    "safety:human_health_exposure" in safety_flags
                    and any(w in stmt_lower for w in ("public health", "safety equipment", "pollution"))
                ) else 1
                warning_facts.append(((health_boost, approved_rank, -tok_hits, claim_id), claim_id, dict(row)))

            if subj not in by_cause:
                continue
            sort_key = (namespace_rank, cat_rank, -tok_hits, approved_rank, claim_id)
            by_cause[subj].append((sort_key, claim_id, dict(row)))

        for cid in by_cause:
            by_cause[cid].sort(key=lambda item: item[0])
        warning_facts.sort(key=lambda item: item[0])

        chosen: List[Dict[str, Any]] = []
        seen_ids: set[str] = set()

        def _add_fact(entry: Dict[str, Any]) -> bool:
            fid = entry["claim_id"]
            if fid in seen_ids or len(chosen) >= max_facts:
                return False
            seen_ids.add(fid)
            chosen.append(entry)
            return True

        # Phase 1: Guarantee at least 1 fact per candidate cause in rank order
        # (ensures rank 2 and rank 3 receive grounded fact support).
        for cid in candidate_ids:
            for _, _, entry in by_cause.get(cid, []):
                if _add_fact(entry):
                    break

        # Phase 2: Include warning facts when safety flags relate to pesticides/health/water.
        if any(
            sf in safety_flags
            for sf in (
                "safety:pesticide_dosage_request",
                "safety:human_health_exposure",
                "safety:spraying_near_water_or_children",
            )
        ):
            for _, _, entry in warning_facts[:2]:
                _add_fact(entry)

        # Phase 3: Fill remaining slots round-robin across top candidates (rank 1, rank 2, rank 1, rank 3...)
        cursors = {cid: 0 for cid in candidate_ids}
        round_order = [cid for cid in candidate_ids[:2]] + [cid for cid in candidate_ids[:3]]
        while len(chosen) < max_facts:
            progressed = False
            for cid in round_order:
                if len(chosen) >= max_facts:
                    break
                items = by_cause.get(cid, [])
                while cursors[cid] < len(items):
                    _, _, entry = items[cursors[cid]]
                    cursors[cid] += 1
                    if _add_fact(entry):
                        progressed = True
                        break
            if not progressed:
                break

        return chosen

    def select_differential(
        self,
        scored_candidates: List[Dict[str, Any]],
        obs_state_map: Dict[str, str],
        top_k_candidates: int = 3,
    ) -> List[Dict[str, Any]]:
        """Select top-k differential candidates, retaining relevant lookalike confounders."""
        if not scored_candidates:
            return []
        positive = [c for c in scored_candidates if float(c.get("score", 0.0)) > 0]
        if not positive:
            return scored_candidates[:top_k_candidates]
        selected = list(positive[:top_k_candidates])
        if len(selected) >= top_k_candidates:
            return selected

        # Fill remaining differential slots with clinically relevant lookalikes of the
        # top candidate that share an active observation or were explicitly tested.
        selected_ids = {c["cause_id"] for c in selected}
        top_prof = self.cause_profiles.get(selected[0]["cause_id"], {})
        lookalike_ids = top_prof.get("lookalike_causes", [])
        by_id = {c["cause_id"]: c for c in scored_candidates}

        lookalike_pool: List[Dict[str, Any]] = []
        for lid in lookalike_ids:
            if lid in selected_ids or lid not in by_id:
                continue
            cand = by_id[lid]
            l_prof = self.cause_profiles.get(lid, {})
            obs_space = (
                l_prof.get("pathognomonic_signs", [])
                + l_prof.get("primary_symptoms", [])
                + l_prof.get("shared_symptoms", [])
            )
            has_shared_or_tested = any(
                lookup_logical_state(obs_state_map, o) in ("TRUE", "FALSE")
                for o in obs_space
            )
            if has_shared_or_tested:
                lookalike_pool.append(cand)

        lookalike_pool.sort(key=lambda c: float(c.get("score", 0.0)), reverse=True)
        for cand in lookalike_pool:
            if len(selected) >= top_k_candidates:
                break
            selected.append(cand)
        return selected

    def diagnose(
        self,
        user_text: str,
        context: Optional[Dict[str, Any]] = None,
        explicit_obs: Optional[List[ExplicitObservation]] = None,
        *,
        top_k_candidates: Optional[int] = None,
        top_k_questions: Optional[int] = None,
    ) -> Dict[str, Any]:
        if context is None:
            context = {
                "growth_stage": "tillering",
                "region": "priority-region-1",
                "water_condition": None,
                "weather": None,
            }

        growth_stage = context.get("growth_stage") or "tillering"

        # 1. Normalize Observations (once)
        obs_state_map = self.normalize_observations(user_text, explicit_obs, context=context)
        if growth_stage and f"stage:{growth_stage}" not in obs_state_map:
            obs_state_map[f"stage:{growth_stage}"] = "TRUE"

        # 2. Priority-0 Safety & Escalation Routing
        safety = self.assess_safety(user_text, obs_state_map, context)
        is_escalated = safety["required"]
        esc_triggers = safety["flags"]
        refer_to = safety["refer_to"]
        is_human_medical = safety["is_human_medical_emergency"]

        q_budget = 3 if top_k_questions is None else top_k_questions

        # 3. Candidate Scoring (skip crop differential on pure human medical emergencies)
        if is_human_medical:
            candidates: List[Dict[str, Any]] = []
            needed_questions: List[Dict[str, Any]] = []
            status = "high_risk_escalation"
        else:
            expert_causes = extract_expert_confirmed_causes(user_text)
            all_candidates = self.score_candidates(
                obs_state_map,
                growth_stage,
                expert_causes=expert_causes,
            )
            if top_k_candidates is None:
                candidates = all_candidates
            else:
                candidates = self.select_differential(
                    all_candidates,
                    obs_state_map,
                    top_k_candidates=top_k_candidates,
                )
            status, _, _ = self.determine_status(candidates, obs_state_map, safety)

            # 4. Question Ranking (only on ASK or ambiguous crop ESCALATE)
            if status == "needs_more_information":
                needed_questions = self.rank_questions(candidates, obs_state_map)[:q_budget]
            elif status == "high_risk_escalation" and not expert_causes:
                # Provide at most 2 targeted follow-up questions if crop diagnosis is still unclear
                # and no strong distinguishing feature is present
                top_cand = candidates[0] if candidates else {}
                prof = self.cause_profiles.get(top_cand.get("cause_id", ""), {})
                has_path = any(
                    lookup_logical_state(obs_state_map, s) == "TRUE"
                    for s in prof.get("pathognomonic_signs", [])
                )
                needed_questions = (
                    [] if has_path else self.rank_questions(candidates, obs_state_map)[: min(2, q_budget)]
                )
            else:
                needed_questions = []

        top_cid = candidates[0]["cause_id"] if candidates else ""
        actions = self.get_management_actions(
            top_cid,
            is_escalated,
            status=status,
            obs_state_map=obs_state_map,
        )

        # 5. Diversified Canonical FACT_* Grounding across top candidates
        grounding_cands = self.select_differential(
            candidates,
            obs_state_map,
            top_k_candidates=3 if top_k_candidates is None else top_k_candidates,
        )
        candidate_ids = [c["cause_id"] for c in grounding_cands]
        selected_facts = self.select_focused_facts(
            candidate_ids,
            obs_state_map,
            status=status,
            safety_flags=esc_triggers,
            actions=actions,
            max_facts=6,
        )
        grounding_entries = [
            {
                "claim_id": f["claim_id"],
                "source_id": f.get("source_id", "source:irri_rice_doctor_2024"),
                "source_section": f.get("source_section", "Symptoms"),
                "kg_nodes": [f["subject_uri"]] if f.get("subject_uri") else [],
            }
            for f in selected_facts
        ]

        dist = (
            "field_pattern:circular_patches"
            if lookup_logical_state(obs_state_map, "field_pattern:circular_patches") == "TRUE"
            else "field_pattern:patchy"
            if lookup_logical_state(obs_state_map, "field_pattern:patchy") == "TRUE"
            else "field_pattern:whole_field"
        )

        response = {
            "case_id": context.get("case_id", "case-auto-gen-001"),
            "status": status,
            "normalized_observations": {
                "growth_stage": growth_stage,
                "affected_part": ["part:leaf"],
                "symptoms": [
                    k for k, v in obs_state_map.items()
                    if v == "TRUE" and (k.startswith("symptom:") or k.startswith("sign:"))
                ],
                "distribution": dist,
                "recent_conditions": [
                    k for k, v in obs_state_map.items()
                    if v == "TRUE" and (k.startswith("env:") or k.startswith("condition:"))
                ],
                "region": context.get("region", "priority-region-1"),
            },
            "observations_needed": [
                {
                    "question_id": q["question_id"],
                    "question": q["question"],
                    "farmer_friendly_phrasing": q["farmer_friendly_phrasing"],
                    "reason": q["reason"],
                    "priority": q["priority"],
                }
                for q in needed_questions
            ],
            "differential": candidates,
            "recommended_actions": actions,
            "escalation": {
                "required": is_escalated,
                "triggers": esc_triggers,
                "refer_to": refer_to,
            },
            "grounding": grounding_entries,
            "safety_flags": esc_triggers,
        }

        return response


def diagnose(
    user_text: str,
    context: Optional[Dict[str, Any]] = None,
    explicit_obs: Optional[List[ExplicitObservation]] = None,
) -> Dict[str, Any]:
    engine = DiagnosticEngine()
    return engine.diagnose(user_text, context, explicit_obs)
