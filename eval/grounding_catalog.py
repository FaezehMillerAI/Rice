"""Evaluator-owned FACT catalog used by the groundedness metric.

The engine currently projects Richard FACTs inside
``KGRetriever._select_focused_facts`` only after candidate selection.  Model-only
evaluation and target-response oracle checks have no retrieved context, so the
evaluator needs the same projection over the complete source catalog.

This module deliberately does not call the verifier and does not change engine
state.  Its matching follows the retriever's disease-label aliases and
bidirectional cause-term comparison.  A compact-spacing fallback covers the
source spelling ``Brown plant hopper``, which the current inline engine matcher
does not resolve to ``pest:brown_planthopper``.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
import hashlib
import json
import re
import unicodedata
from typing import Any, Mapping


_ENGINE_DISEASE_ALIASES = {
    "bacterial blight": "bacterial leaf blight",
    "yellow stem borer": "stem borer",
}

# SOURCE_028 is explicitly about nitrogen excess, for which the cause registry
# has no canonical ID.  Mapping it to nitrogen deficiency would create false
# support merely because both source groups use the broad label ``Nitrogen``.
_AMBIGUOUS_SOURCE_GROUPS = {
    ("nitrogen", "SOURCE_028"): "nitrogen_excess_missing_from_cause_registry",
}


def _normalize(value: object) -> str:
    text = unicodedata.normalize("NFKC", str(value)).casefold()
    return " ".join(re.findall(r"[a-z0-9]+", text))


def _predicate_slug(category: object) -> str:
    """Mirror the predicate projection in ``engine.retriever``."""
    text = str(category).strip().lower()
    return "".join(char if char.isalnum() else "_" for char in text).strip("_") or "hasFact"


def resolve_source_cause(
    disease_label: object,
    causes: Mapping[str, Mapping[str, Any]],
) -> tuple[str, str]:
    """Resolve one source disease label with the engine retrieval convention.

    Returns ``(cause_id, method)`` and rejects missing or ambiguous matches so a
    scoring dependency cannot silently change with registry ordering.
    """
    raw_label = _normalize(disease_label)
    label = _ENGINE_DISEASE_ALIASES.get(raw_label, raw_label)
    if not label:
        raise ValueError("Richard FACT has an empty disease label")

    candidate_terms = {
        cause_id: _normalize(cause_id.split(":", 1)[-1].replace("_", " "))
        for cause_id in causes
    }
    direct = [
        cause_id
        for cause_id, term in candidate_terms.items()
        if term and (term in label or label in term)
    ]
    if len(direct) == 1:
        return direct[0], "engine_bidirectional_term_match"
    if len(direct) > 1:
        raise ValueError(
            f"Ambiguous Richard disease label {disease_label!r}: {sorted(direct)}"
        )

    compact_label = label.replace(" ", "")
    compact = [
        cause_id
        for cause_id, term in candidate_terms.items()
        if term and (
            term.replace(" ", "") in compact_label
            or compact_label in term.replace(" ", "")
        )
    ]
    if len(compact) == 1:
        return compact[0], "compact_spacing_compatibility"
    if len(compact) > 1:
        raise ValueError(
            f"Ambiguous compact Richard disease label {disease_label!r}: {sorted(compact)}"
        )
    raise ValueError(f"No canonical cause for Richard disease label {disease_label!r}")


def build_grounding_fact_catalog(
    *,
    claims: Mapping[str, Mapping[str, Any]],
    richard_facts: Mapping[str, Mapping[str, Any]],
    causes: Mapping[str, Mapping[str, Any]],
) -> tuple[dict[str, dict[str, str]], dict[str, Any]]:
    """Project provenance claims and Richard FACTs into one evaluator catalog."""
    records = {
        str(claim_id): {str(key): str(value) for key, value in deepcopy(row).items()}
        for claim_id, row in claims.items()
    }
    mapped_by_cause: Counter[str] = Counter()
    mapping_methods: Counter[str] = Counter()
    source_labels: Counter[str] = Counter()
    ambiguous: dict[str, str] = {}

    for fact_id, row in richard_facts.items():
        fact_id = str(fact_id)
        if fact_id in records:
            raise ValueError(f"Grounding FACT ID collides with provenance claim: {fact_id}")
        raw_label = str(row.get("disease", "")).strip()
        source_id = str(row.get("source_id", "")).strip() or "source:irri_rice_doctor_2024"
        source_labels[raw_label] += 1
        ambiguity = _AMBIGUOUS_SOURCE_GROUPS.get((_normalize(raw_label), source_id))
        if ambiguity is None:
            cause_id, method = resolve_source_cause(raw_label, causes)
            mapped_by_cause[cause_id] += 1
            mapping_methods[method] += 1
        else:
            cause_id = ""
            ambiguous[fact_id] = ambiguity

        category = str(row.get("category", "")).strip()
        records[fact_id] = {
            "claim_id": fact_id,
            "subject_uri": cause_id,
            "predicate_uri": f"rice:{_predicate_slug(category)}",
            "object_uri": "",
            "source_id": source_id,
            "source_section": category,
            "source_text_span": str(row.get("statement", "")).strip(),
        }

    source_payload = json.dumps(
        richard_facts, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    audit = {
        "catalog_record_count": len(records),
        "provenance_claim_count": len(claims),
        "source_fact_count": len(richard_facts),
        "mapped_source_fact_count": sum(mapped_by_cause.values()),
        "ambiguous_source_fact_count": len(ambiguous),
        "mapped_source_facts_by_cause": dict(sorted(mapped_by_cause.items())),
        "source_disease_label_counts": dict(sorted(source_labels.items())),
        "mapping_method_counts": dict(sorted(mapping_methods.items())),
        "ambiguous_source_facts": dict(sorted(ambiguous.items())),
        "source_fact_sha256": hashlib.sha256(source_payload).hexdigest(),
        "mapping_rule": (
            "engine disease aliases + bidirectional canonical cause-ID term match; "
            "compact-spacing compatibility; known out-of-registry source groups fail closed"
        ),
        "semantic_scope": (
            "primary source-group support; not statement-level entailment or a many-to-many "
            "FACT-to-cause annotation"
        ),
    }
    return records, audit
