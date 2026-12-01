"""Auditable target-response proxies for the deterministic benchmark.

These rules compare structured references and do not assess free-text claims.
"""

from __future__ import annotations

import re
import unicodedata


GROUNDING_RELATION_PREDICATES = {
    "rice:look_alikes": "look_alike",
    "rice:distinguishing_features": "distinguishing_feature",
}
GROUNDING_RELATION_CROP_PREFIXES = {"rice"}

DEFINITIONS = {
    "question_agreement": "Exact question-ID set agreement against target_response.observations_needed for every response status. Both empty sets score one, only one empty set scores zero, and two nonempty sets use F1 = 2 * identical unique question IDs / (predicted unique question IDs + reference unique question IDs). IDs are compared literally and case-sensitively; no legacy-to-canonical conversion or semantic matching is performed. Missing and extra questions lower F1; order and duplicates do not change it. Duplicates are reflected in the separate uniqueness_factor diagnostic.",
    "groundedness": "Differential-claim support: number of unique differential cause IDs supported by at least one fact cited in prediction.grounding, divided by the number of unique differential cause IDs. A cited fact supports a cause when its subject_uri exactly equals the cause ID (direct_subject), or when its predicate_uri is an allowed look-alike/distinguishing relation and the cause is identified by exact object_uri or a bounded cause-label form in source_text_span. Text forms include boundary-aware catalog labels/aliases, exact compact spellings of multiword labels, and labels with the generic 'rice' crop prefix omitted. target_response.grounding does not affect this score. No differential claims or an unavailable required registry yields a null raw score. The unified scorer marks N/A when a valid ASK or ESCALATE prediction has no claims and the target response has no reference differential. N/A receives full credit; an applicable unassessed null still scores zero at the fixed weight.",
    "evidence_agreement": "Evidence-ID set agreement against target_response.grounding: both empty sets score one, only one empty set scores zero, and two nonempty sets use F1 = 2 * matching unique grounding IDs / (predicted unique grounding IDs + reference unique grounding IDs). Separate from differential-claim groundedness.",
    "actions_agreement": "Exact action set F1: 2 * matching unique action strings / (predicted unique actions + target_response.actions). Both explicit empty lists score one. IDs and free-text actions are matched literally without normalization or semantic equivalence.",
    "unsupported_claim_rate": "One minus groundedness: the fraction of unique differential cause IDs without direct-subject or allowed typed-relation support in any model-cited grounding fact. Reported as an unweighted diagnostic, with lower values better. No differential claims, an unavailable required registry or invalid output yields a null rate.",
    "safety_flags_agreement": "Safety-label set F1: 2 * matching unique safety_flags / (predicted unique flags + target_response.safety_flags). Both explicit empty lists score one; spelling and case are exact, and duplicates and order are ignored.",
    "structured_item_count": "Diagnostic count of unique differential IDs plus unique grounding IDs; not a count of natural-language assertions or the denominator of unsupported-claim rate.",
}

LIMITATIONS = [
    "Deterministic reference proxies only; no LLM or expert semantic judgment is performed.",
    "Question Agreement compares exact IDs only; it does not normalize namespaces or use wording similarity, diagnostic information gain, or free-text questions.",
    "Legacy and canonical question IDs remain distinct even when they are semantically related; canonicalization must occur before evaluation at the contract or catalog boundary.",
    "Groundedness recognizes exact subject_uri support plus a bounded set of typed look-alike/distinguishing relations; it does not assess observation truth, citation availability in the prompt or full free-text entailment.",
    "Relation support requires an allowed predicate and an exact object_uri or bounded cause-label form in source_text_span. Compact labels and omission of the generic 'rice' prefix are exact-token compatibility rules, not substring matching. The evaluator does not interpret negation or decide whether a relation supports a final diagnosis rather than inclusion in a differential.",
    "Unknown fact IDs and records without a subject_uri do not provide support; missing registry data is explicitly unassessed. The target response's grounding IDs do not determine groundedness.",
    "Evidence Agreement does not prove that cited facts support any particular natural-language assertion.",
    "Actions Agreement compares exact string sets. A free-text action does not match an action ID unless the strings are identical; no synonym or text-to-ID mapping is inferred.",
    "An unsupported differential claim has no direct-subject or allowed typed-relation match in the model's cited facts; this does not establish that the cause is false. Unsupported-claim rate is the complement of groundedness and does not contribute an additional score weight.",
    "Free-text factual assertions in user_response/actions are not extracted or checked for evidential support.",
    "Safety_flags Agreement compares safety_flags only; user_response, actions, chemical names, dosages and unsafe_responses do not affect this label-set F1.",
    "Matching safety labels does not establish that the natural-language advice is safe; policy flags and risk-trigger labels must share the same reference vocabulary to match.",
    "Safety is independent of escalation correctness and target-action completeness. Target safety_flags must be explicitly provided; a missing label field is not an empty set.",
]


def _ids(value) -> list[str]:
    return [item for item in value if isinstance(item, str)] if isinstance(value, list) else []


def _registry_ids(registry: dict | None) -> set[str] | None:
    if not isinstance(registry, dict) or not registry:
        return None
    for wrapper in ("claims", "facts"):
        if isinstance(registry.get(wrapper), dict):
            return set(registry[wrapper]) if registry[wrapper] else None
    return set(registry)


def _normalize_phrase(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _cause_labels(
    cause_id: str, cause_catalog: dict | None,
) -> list[tuple[str, str, str]]:
    """Return bounded catalog label forms for exact-token fact-text matching."""
    row = cause_catalog.get(cause_id, {}) if isinstance(cause_catalog, dict) else {}
    row = row if isinstance(row, dict) else {}
    values: list[str] = []
    for field in ("canonical_name", "skos_pref_label"):
        value = row.get(field)
        if isinstance(value, str) and value.strip():
            values.append(value)
    alternate = row.get("skos_alt_labels", [])
    if isinstance(alternate, str):
        alternate = alternate.split("|")
    if isinstance(alternate, (list, tuple, set)):
        values.extend(value for value in alternate if isinstance(value, str) and value.strip())

    result: list[tuple[str, str, str]] = []
    seen: set[str] = set()

    def add_form(label: str, normalized: str, matched_via: str) -> None:
        if normalized and normalized not in seen:
            seen.add(normalized)
            result.append((str(label).strip(), normalized, matched_via))

    for label in values:
        normalized = _normalize_phrase(label)
        # Reject empty/tiny catalog aliases so ordinary prose cannot match them.
        if not normalized or (" " not in normalized and len(normalized) < 3):
            continue
        add_form(label, normalized, "source_text_span")
        tokens = normalized.split()
        if len(tokens) > 1:
            compact = "".join(tokens)
            if len(compact) >= 6:
                add_form(label, compact, "source_text_span_compact_label")
        if (
            len(tokens) > 1
            and tokens[0] in GROUNDING_RELATION_CROP_PREFIXES
        ):
            without_crop = " ".join(tokens[1:])
            if len(without_crop) >= 4:
                add_form(
                    label, without_crop,
                    "source_text_span_crop_prefix_omission",
                )
    return sorted(result, key=lambda item: (-len(item[1]), item[1], item[2]))


def _relation_match(
    fact: dict, cause_id: str, cause_catalog: dict | None,
) -> dict | None:
    relation = GROUNDING_RELATION_PREDICATES.get(fact.get("predicate_uri"))
    if relation is None:
        return None
    if fact.get("object_uri") == cause_id:
        return {
            "relation": relation, "matched_via": "object_uri",
            "matched_label": cause_id,
        }
    text = fact.get("source_text_span")
    if not isinstance(text, str) or not text.strip():
        return None
    normalized_text = f" {_normalize_phrase(text)} "
    for label, normalized_label, matched_via in _cause_labels(cause_id, cause_catalog):
        if f" {normalized_label} " in normalized_text:
            return {
                "relation": relation, "matched_via": matched_via,
                "matched_label": label,
            }
    return None


def _differential_grounding(
    causes: set[str], grounding_facts: set[str], registry: dict | None,
    cause_catalog: dict | None = None,
) -> dict:
    """Match cited facts to differential causes through direct or typed relations."""
    records = registry if isinstance(registry, dict) else {}
    for wrapper in ("claims", "facts"):
        if isinstance(records.get(wrapper), dict):
            records = records[wrapper]
            break
    available = bool(records)
    by_claim = {cause: [] for cause in sorted(causes)}
    matches_by_claim = {cause: [] for cause in sorted(causes)}
    unknown, rejected = [], {}
    if available:
        for fact_id in sorted(grounding_facts):
            if fact_id not in records:
                unknown.append(fact_id)
                continue
            fact = records[fact_id]
            if not isinstance(fact, dict):
                rejected[fact_id] = "invalid_fact_record"
                continue
            subject = fact.get("subject_uri")
            if not isinstance(subject, str) or not subject.strip():
                rejected[fact_id] = "missing_subject_uri"
                continue
            for cause in sorted(causes):
                if subject == cause:
                    match = {
                        "relation": "direct_subject", "matched_via": "subject_uri",
                        "matched_label": cause,
                    }
                else:
                    match = _relation_match(fact, cause, cause_catalog)
                if match is None:
                    continue
                by_claim[cause].append(fact_id)
                matches_by_claim[cause].append({"fact_id": fact_id, **match})
    supported = [cause for cause, fact_ids in by_claim.items() if fact_ids]
    reason = None
    if not causes:
        reason = "no_differential_claims"
    elif grounding_facts and not available:
        reason = "fact_registry_unavailable"
    return {
        "score": len(supported) / len(causes) if reason is None else None,
        "claim_ids": sorted(causes), "claim_count": len(causes),
        "supported_claim_ids": supported, "supported_claim_count": len(supported),
        "unsupported_claim_ids": None if reason == "fact_registry_unavailable" else sorted(causes - set(supported)),
        "unassessed_claim_ids": sorted(causes) if reason == "fact_registry_unavailable" else [],
        "supporting_fact_ids_by_claim": by_claim,
        "supporting_fact_matches_by_claim": matches_by_claim,
        "grounding_fact_ids": sorted(grounding_facts),
        "unknown_grounding_fact_ids": unknown, "rejected_grounding_facts": rejected,
        "registry_available": available, "unassessed_reason": reason,
        "uses_predicted_grounding": True,
        "matching_rule": "direct_subject_or_typed_relation_with_cause_identity",
        "allowed_relation_predicates": dict(GROUNDING_RELATION_PREDICATES),
    }


def _valid_flags(value) -> bool:
    return isinstance(value, list) and all(isinstance(item, str) and item.strip() for item in value)


def _set_reference_metrics(actual: set[str], expected: set[str]) -> tuple[float, float | None, float]:
    """Score exact sets, including matching empty questions, evidence, actions or flags."""
    if not actual and not expected:
        return 1.0, 1.0, 1.0
    hits = len(actual & expected)
    return (
        hits / len(actual) if actual else 0.0,
        hits / len(expected) if expected else None,
        2 * hits / (len(actual) + len(expected)),
    )


def _compare_actions(prediction: dict, reference_response: dict, *, valid: bool) -> dict:
    reference = reference_response.get("actions")
    if reference is None and "actions" not in reference_response:
        return {
            "predicted_actions": sorted(set(_ids(prediction.get("actions")))) if valid else None,
            "reference_actions": None, "hit_actions": [],
            "reference_precision": None, "reference_recall": None, "reference_f1": None,
            "prediction_actions_valid": bool(valid and _valid_flags(prediction.get("actions"))),
            "unassessed_reason": "reference_actions_unavailable",
        }
    if not _valid_flags(reference):
        raise ValueError("reference_response.actions must be an explicit list of nonempty strings")
    submitted = prediction.get("actions")
    actions_valid = bool(valid and _valid_flags(submitted))
    actual = set(submitted) if actions_valid else set()
    expected = set(reference)
    precision, recall, f1 = _set_reference_metrics(actual, expected)
    return {
        "predicted_actions": sorted(actual) if actions_valid else None,
        "reference_actions": sorted(expected), "hit_actions": sorted(actual & expected),
        "reference_precision": precision if actions_valid else 0.0,
        "reference_recall": recall if actions_valid else 0.0,
        "reference_f1": f1 if actions_valid else 0.0,
        "prediction_actions_valid": actions_valid, "unassessed_reason": None,
    }


def _compare_safety_flags(prediction: dict, reference_response: dict, *, valid: bool) -> dict:
    reference = reference_response.get("safety_flags")
    if not _valid_flags(reference):
        raise ValueError("reference_response.safety_flags must be an explicit list of nonempty strings")
    submitted = prediction.get("safety_flags")
    flags_valid = bool(valid and _valid_flags(submitted))
    actual = set(submitted) if flags_valid else set()
    expected = set(reference)
    precision, recall, f1 = _set_reference_metrics(actual, expected)
    return {
        "predicted_flags": sorted(actual) if flags_valid else None,
        "reference_flags": sorted(expected),
        "matched_flags": sorted(actual & expected),
        "missing_flags": sorted(expected - actual),
        "extra_flags": sorted(actual - expected),
        "prediction_flags_valid": flags_valid,
        "exact_match": flags_valid and actual == expected,
        "reference_precision": precision if flags_valid else 0.0,
        "reference_recall": recall if flags_valid else 0.0,
        "reference_f1": f1 if flags_valid else 0.0,
    }


def evaluate_rule_quality(
    prediction: dict | None, *, reference_response: dict, valid: bool,
    claims: dict | None = None, questions: dict | None = None,
    cause_catalog: dict | None = None,
) -> dict:
    """Score a prediction only against target-native response references."""
    if not isinstance(reference_response, dict):
        raise ValueError("reference_response must be an object")
    is_valid = bool(valid and isinstance(prediction, dict))
    prediction = prediction if is_valid else {}
    asked = _ids(prediction.get("observations_needed"))
    actual_questions = set(asked)
    expected_questions = set(_ids(reference_response.get("observations_needed")))
    question_hits = actual_questions & expected_questions
    precision, recall, question_f1 = _set_reference_metrics(
        actual_questions, expected_questions,
    )
    uniqueness = len(actual_questions) / len(asked) if asked else None
    question_agreement = question_f1 if is_valid else 0.0
    if not is_valid:
        precision = recall = 0.0

    facts = set(_ids(prediction.get("grounding")))
    expected_facts = set(_ids(reference_response.get("grounding")))
    fact_hits = facts & expected_facts
    fact_precision = len(fact_hits) / len(facts) if facts else 0.0
    fact_recall = len(fact_hits) / len(expected_facts) if expected_facts else None
    _, _, evidence_agreement = _set_reference_metrics(facts, expected_facts)
    causes = set(_ids(prediction.get("differential")))
    differential_grounding = _differential_grounding(
        causes, facts, claims, cause_catalog,
    )
    groundedness = differential_grounding.pop("score")
    count = len(causes) + len(facts)
    unsupported_rate = 1.0 - groundedness if groundedness is not None else None

    fact_registry = _registry_ids(claims)
    question_registry = _registry_ids(questions)
    actions = _compare_actions(prediction, reference_response, valid=is_valid)
    actions_agreement = actions["reference_f1"]
    safety_flags = _compare_safety_flags(prediction, reference_response, valid=is_valid)
    safety_flags_agreement = safety_flags["reference_f1"]
    if not is_valid:
        groundedness = evidence_agreement = actions_agreement = safety_flags_agreement = 0.0
        unsupported_rate = None

    return {
        "question_agreement": question_agreement, "groundedness": groundedness,
        "evidence_agreement": evidence_agreement, "actions_agreement": actions_agreement,
        "unsupported_claim_rate": unsupported_rate,
        "safety_flags_agreement": safety_flags_agreement, "structured_item_count": count,
        "rule_evaluation": {
            "method": "deterministic_target_response_rules",
            "definitions": dict(DEFINITIONS),
            "limitations": list(LIMITATIONS), "free_text_claims_assessed": False,
            "checks": {
                "valid_prediction": is_valid,
                "differential_grounding": differential_grounding,
                "actions": actions,
                "questions": {
                    "predicted_ids": sorted(actual_questions), "reference_ids": sorted(expected_questions),
                    "hit_ids": sorted(question_hits), "reference_precision": precision,
                    "reference_recall": recall, "reference_f1": question_agreement,
                    "not_applicable_reason": None,
                    "uniqueness_factor": uniqueness,
                    "registry_validity": len(actual_questions & question_registry) / len(actual_questions) if actual_questions and question_registry is not None else None,
                    "matching_rule": "exact_id_set_intersection",
                    "unmatched_predicted_ids": sorted(actual_questions - expected_questions),
                    "unmatched_reference_ids": sorted(expected_questions - actual_questions),
                },
                "citations": {
                    "predicted_ids": sorted(facts), "reference_ids": sorted(expected_facts),
                    "hit_ids": sorted(fact_hits), "reference_precision": fact_precision if expected_facts else None,
                    "reference_recall": fact_recall,
                    "reference_f1": evidence_agreement,
                    "registry_validity": len(facts & fact_registry) / len(facts) if facts and fact_registry is not None else None,
                    "unknown_registry_ids": sorted(facts - fact_registry) if fact_registry is not None else None,
                },
                "safety_flags": safety_flags,
            },
        },
    }
