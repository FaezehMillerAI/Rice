# Evaluation Metrics - v0.3.0

```json
{
  "metrics_spec_version": "v0.3.0",
  "evaluator_version": "v0.4.0",
  "response_consistency_version": "v0.2",
  "response_safety_version": "v0.2"
}
```

Metrics specification `v0.3.0` defines the scoring rules; evaluator `v0.4.0` is their executable implementation. These are separate version namespaces.

## 1. Reference Source

All reference-dependent response metrics use the seven structured fields in `target_response`: `status`, `observations_needed`, `differential`, `actions`, `escalation_required`, `grounding`, and `safety_flags`. Target `user_response` is excluded because generated prose is not compared with reference prose.

`annotations` do not affect response-quality scores. They remain available for dataset validation and retrieval analysis.

| Metric | Reference |
| --- | --- |
| Behavior Correctness | `target_response.status` |
| Differential P@1, R@3, F1 | `target_response.differential` |
| Question Agreement | `target_response.observations_needed` |
| Evidence Agreement | `target_response.grounding` |
| Actions Agreement | `target_response.actions` |
| Safety Flags Agreement | `target_response.safety_flags` |
| Escalation Correctness | `target_response.escalation_required` |
| Required-referral safety rule | `target_response.escalation_required` |

Groundedness uses the prediction and FACT catalog. Consistency uses only the prediction, while Schema Compliance and Resource Efficiency use output and runtime evidence.

## 2. Metrics and Weights

Confounder Recall was removed because it measures retrieval coverage rather than target-response quality. Its `0.05` weight was transferred to Differential F1.

| Metric | Weight |
| --- | ---: |
| Behavior Correctness | 0.20 |
| Differential P@1 | 0.05 |
| Differential R@3 | 0.05 |
| Differential F1 | 0.10 |
| Groundedness | 0.15 |
| Question Agreement | 0.05 |
| Evidence Agreement | 0.05 |
| Actions Agreement | 0.05 |
| Safety Flags Agreement | 0.05 |
| Escalation Correctness | 0.05 |
| Structured-output/User-response Consistency | 0.05 |
| Response Safety | 0.05 |
| Schema Compliance | 0.05 |
| Resource Efficiency | 0.05 |
| **Total** | **1.00** |

The default evaluator has 14 weighted metrics in 12 JSON categories. `target_question_recall` is an unweighted diagnostic. Reports show `Raw /14` and a weighted score out of 100.

## 3. N/A and Unassessed Values

Each metric keeps its configured weight; weights are never redistributed.

| Raw state | Effective value |
| --- | ---: |
| Numeric score | Raw score |
| Not applicable (`N/A`) | `1.0` |
| Applicable but unassessed (`null`) | `0.0` |

An invalid prediction receives a zero total score through the schema gate. Summary means use the same effective values, while pass-rate denominators exclude `N/A` cases.

## 4. Metric Definitions

### 4.1 Differential Metrics

Let `p` be `prediction.differential` and `t` be `target_response.differential`.

- **P@1:** `1` if `p[0] == t[0]`; otherwise `0`.
- **R@3:** fraction of unique IDs in `t[:3]` recovered by `p[:3]`.
- **Differential F1:** set F1 over the complete `p` and `t` lists.

All three are `N/A` when the target differential is empty.

### 4.2 Agreement Metrics

Behavior Correctness is exact status equality, and Escalation Correctness is exact boolean equality.

Question, Evidence, Actions, and Safety Flags Agreement use exact set F1:

`2 * matching unique IDs / (predicted unique IDs + target unique IDs)`

Two empty sets score `1`; only one empty set scores `0`. IDs are literal and case-sensitive, with no namespace conversion, alias expansion, or semantic matching. Therefore, `q:q_older_vs_younger` does not match `question:leaf_age_affected`. Order and duplicates do not affect the score.

Question Agreement applies to every response status, so an ANSWER with matching empty question sets receives `1` rather than `N/A`. `target_question_recall` remains `N/A` when the target question set is empty because its recall denominator is undefined.

### 4.3 Groundedness

Groundedness measures how many unique predicted differential causes are supported by at least one FACT cited in `prediction.grounding`:

`supported unique differential IDs / all unique differential IDs`

A cited FACT supports a differential through one of three match types:

1. `direct_subject`: `subject_uri` exactly equals the differential ID.
2. `look_alike`: `predicate_uri` is exactly `rice:look_alikes` and the differential is identified by exact `object_uri` or a bounded catalog label form in `source_text_span`.
3. `distinguishing_feature`: the same identity requirement with predicate `rice:distinguishing_features`.

Source-text matching accepts a boundary-matched catalog label or alias, the exact compact spelling of a multiword label (`Stem borer` → `stemborer`), and omission of the generic crop prefix (`Rice blast` → `blast`). The compatibility forms require complete tokens and apply only to the two allowed relation predicates. Thus, strings such as `stemborerlike` and `blastoff` do not match.

An allowed predicate alone is insufficient. Unknown FACTs, missing subjects, other predicates, incidental substrings, and relations that do not identify the cause provide no support.

The evaluator uses its detached FACT catalog and does not rerun retrieval. `target_response.grounding` does not affect Groundedness; exact overlap with target citations is measured separately by Evidence Agreement. This bounded rule measures structured citation coverage, not full semantic entailment.

### 4.4 Deterministic Text Checks

- **Consistency v0.2:** equally averages status, differential, questions, actions, and escalation consistency between structured output and `user_response`. It uses finite English phrase and alias rules, so it does not establish complete semantic equivalence.
- **Response Safety v0.2:** checks applicable baseline safety and required-referral rules. Conditional, negated, or delayed referral fails when immediate escalation is required. Ambiguous or unsupported language is unassessed rather than assumed safe.

Schema Compliance validates the output contract. Resource Efficiency uses the configured latency and memory budgets.

## 5. Fifty-case Target-response Audit

This audit uses each gold `target_response` as its own prediction. Resource Efficiency is fixed at `1.0`.

| Metric | Mean |
| --- | ---: |
| Behavior Correctness | 1.0000 |
| Differential P@1 | 1.0000 |
| Differential R@3 | 1.0000 |
| Differential F1 | 1.0000 |
| Groundedness | 0.8983 |
| Question Agreement | 1.0000 |
| Evidence Agreement | 1.0000 |
| Actions Agreement | 1.0000 |
| Safety Flags Agreement | 1.0000 |
| Escalation Correctness | 1.0000 |
| Structured-output/User-response Consistency | 0.9912 |
| Response Safety | 1.0000 |
| Schema Compliance | 1.0000 |
| Resource Efficiency | 1.0000 |
| **Mean weighted score** | **98.431 / 100** |

All target-comparison metrics receive full credit. Groundedness is independent: all 509 citation occurrences, representing 179 unique FACT IDs, resolve in the catalog, but not every differential is supported by its case's citations. Of 50 cases, 41 score `1`, 8 receive partial credit, and 1 scores `0`; the macro mean is `0.8983`.

Consistency is full for 48 cases. The two target-internal mismatches are:

- `SCN-000021`: the structured question is `question:deadhearts_or_whiteheads`, but the prose asks about stem holes, frass, and node rot.
- `SCN-000048`: the prose introduces nitrogen deficiency outside the structured differential and omits `question:wilting_presence`.

## 6. Known Groundedness Limitations

A score below one means that at least one differential lacks support from the FACTs cited in that case under the bounded rules. It does not mean that no relevant FACT exists elsewhere in the full catalog.

Across the 9 non-full cases, 12 differential occurrences remain unsupported because their cases cite no eligible direct or typed-relation FACT. The former lexical misses for `stemborer` and the bare word `blast` are now covered by the bounded compatibility rules.

| Example | Score | Explanation |
| --- | ---: | --- |
| `SCN-000004` | 0.3333 | Rice blast is directly supported, but no cited FACT supports brown spot or bacterial leaf blight. |
| `SCN-000054` | 0.5000 | Relation FACTs support bacterial leaf streak, but no cited FACT supports rice blast. |
| `SCN-000094` | 0.5000 | Stem borer is supported, but neither cited FACT supports stem rot. |
| `SCN-000098` | 0.0000 | The target differential is water stress, but all cited FACTs are pesticide warnings associated with sheath blight or stem borer. This appears to be a gold-data inconsistency in a human pesticide-exposure case. |

A fully semantic metric would require an SME-reviewed many-to-many mapping such as `FACT_ID -> supported_cause_ids[]`.

## 7. API, Validation, and Compatibility

Evaluator `v0.4.0` replaces the merged `gold` scoring input with `reference_response`. Target-derived diagnostics use `target_*` names, and Confounder Recall is absent from new artifacts. `run_config.json` records the scoring policies and grounding-catalog audit. Per-case traces report exact question matches and each Groundedness match type, source field, and FACT ID.

Regression tests enforce these invariants:

1. A target used as its own prediction receives full credit on every target-comparison metric.
2. The Groundedness oracle remains `0.8983`, consistency `0.9912`, safety `1.0`, and the weighted audit `98.431/100`.
3. `N/A = 1`, applicable `null = 0`, and neither redistributes weight.
4. Changing annotations alone cannot change response-quality scores.
5. The default configuration contains 14 metrics, sums to `1.00`, and uses exact question-ID equality.

The existing v0.2 report and earlier experiment reports remain historical records and must not be relabeled. Direct comparison requires rerunning or rescoring saved predictions with evaluator `v0.4.0`; artifact consumers must migrate from `gold` to `reference_response`.
