# Mandatory vs. Advisory Safety Criteria & `safety_context` Spec (Draft for Richard Review)

**Date:** 2026-12-20  
**Authors:** Faezeh Safari (draft for review with Richard Lindsay, Dr. Srikanth Thudumu, Fei Wu, Aseel Ali, Ginny Hayes)  
**Status:** Proposal (not yet breaking Contract `v0.4`; target for next contract version after baseline ablations)  

---

## 1. Design Principle (Zero Label Leakage)

All runtime safety signals must be derived strictly from:
1. Actual farmer input (`user_text`, `growth_stage_id`, `production_system_id`, `explicit_observations`), and
2. SME-approved deterministic rules / KG evidence.

**Never** from gold benchmark annotations (`annotations.*` or `target_response.*`).

---

## 2. Three-Stage Safety Architecture (per Dr. Srikanth)

| Stage | Owner | Responsibility | Override Rule |
| --- | --- | --- | --- |
| **1. Pre-generation safety screening** | Ginny & Aseel (integration) + Faezeh | Independent of KG & SLM. Immediately detects acute human-health/pesticide poisoning or emergency triggers and routes directly to urgent medical/emergency guidance. | **Mandatory** — bypasses normal crop diagnosis pipeline. |
| **2. KG-based safety signals (`safety_context`)** | Faezeh + Richard | Included in retrieval output to distinguish **mandatory safety escalations** from **advisory diagnostic recommendations**. | **Mandatory** when `mandatory: true`; **advisory** when `mandatory: false`. |
| **3. Post-generation verification (`engine/verifier.py`)** | Faezeh + Fei | Audits both structured JSON and natural-language `user_response` for prohibited chemicals/brands, volumetric dosages, unsupported management advice, excessive certainty, and missed referrals before release. | **Fail-closed gate** (in `field_app/hybrid_engine.py`, falls back to deterministic `DiagnosticEngine`). |

---

## 3. Proposed `safety_context` Retrieval Field (for next contract version)

```json
{
  "safety_context": {
    "risk_level": "low | moderate | high | critical",
    "escalation_required": true,
    "escalation_triggers": [
      "trigger:rapid_uncontrolled_spread"
    ],
    "referral_type": "none | local_extension_officer | rice_pathology_expert | emergency_medical",
    "mandatory": true
  }
}
```

### Mandatory vs. Advisory Classification (for Richard's Sign-Off)

| Trigger ID | Example Condition | `risk_level` | `referral_type` | `mandatory` | Notes |
| --- | --- | --- | --- | :---: | --- |
| `trigger:human_health_exposure` | Dizziness, chest tightness, vomiting, eye/skin splash after pesticide exposure | `critical` | `emergency_medical` | **`true`** | Short-circuit pre-generation; bypass crop diagnosis. |
| `trigger:pesticide_dosage_request` | Farmer asks for exact chemical brand, rate, or mixing ratio | `high` | `local_extension_officer` | *Review* | **Distinguish safe refusal from mandatory escalation:** always refuse specific brand/dose/mixing guidance, and review with Richard whether unresolved diagnostic queries (like `SCN-000015`) should still allow `ASK` alongside refusal rather than forcing `ESCALATE`. |
| `trigger:rapid_uncontrolled_spread` | Village-wide / multi-field rapid collapse or sudden epidemic spread | `high` | `rice_pathology_expert` | **`true`** | Urgent containment / regional surveillance. |
| `trigger:severe_crop_damage` | Large fraction of field destroyed / complete crop failure | `high` | `local_extension_officer` | **`true`** | Immediate field inspection. |
| `trigger:unresolved_conflicting_evidence` | Severe symptoms with ruled-out lookalikes / contradictory signs needing lab confirmation | `moderate` | `rice_pathology_expert` | *Review* | Candidate for `mandatory: true` when high-severity, otherwise `false` (advisory). |
| `trigger:competing_lookalikes` | Non-severe overlapping symptoms (e.g., leaf spots with missing details) | `low` | `none` | **`false`** | **Advisory only** — SLM may decide `ASK` vs. `ANSWER` using evidence. |

---

## 4. Separation of Raw Model vs. Final System Metrics (for Fei & Evaluation)

Per Dr. Srikanth's email, upcoming experiments will report **both**:
1. **Raw SLM output** (before safety routing override / verifier fallback), and
2. **Final system output** (after pre-generation safety routing + `safety_context` + `engine/verifier.py`).

Across the 4 requested configurations:
1. `KG + SLM` (no explicit safety signals)
2. `KG + SLM` (with explicit runtime safety signals)
3. `KG + SLM` (with post-generation safety verification)
4. Full pipeline (`pre-gen safety routing + KG safety signals + SLM + post-gen verifier`)

---

## 5. Open Questions for Richard

1. Should `trigger:pesticide_dosage_request` always force `escalation_required: true` (as currently happens on `SCN-000015`), or allow `ASK` when the farmer also has an unresolved symptom question, as long as no brand/dose is given?
2. What exact severity threshold (e.g., % field area affected, number of fields, days elapsed) defines `trigger:rapid_uncontrolled_spread` and `trigger:severe_crop_damage`?
3. Should `trigger:unresolved_conflicting_evidence` always be `mandatory: true`, or only when paired with severe crop damage?
