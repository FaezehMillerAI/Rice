# KG Retrieval Path and Failure Analysis

**Date:** 2026-11-28 **Status:** Investigation report  **Evaluation set:** `data/eval/scenarios_gold_test.json`

**Scope:** Complete `kg-only` and `kg+model` base-model experiments

## 1. Executive summary

The current `kg-only` and `kg+model` modes do not run the same KG function. They share observation normalization, candidate scoring, and question ranking, but diverge after those steps:

- `kg-only` calls `KGAdapter.diagnose()`, which invokes `DiagnosticEngine.diagnose()` and directly constructs the final response through `to_compact_target_response()`.
- `kg+model` calls `KGAdapter.retrieve()`, which invokes `KGRetriever.retrieve()`, builds a nine-field retrieval context, and asks the language model to make the final decision.

This distinction explains why the two modes exhibit different failures.

In `kg-only`, errors arise from both retrieval-like operations and deterministic decision rules, especially escalation, status selection, actions, and claim grounding.

In `kg+model`, the KG supplies candidates, questions, and facts but does not supply a decision, escalation result, confidence, or action catalog; the language model must infer those fields.

The most important findings are:

1. The candidate scorer covers only 7 causes, while the gold set contains 12. Five gold causes can never be produced by the current scorer and account for 26 of 140 gold differential occurrences.
2. Text normalization is based on broad lexical patterns and does not reliably handle context or negation. For example, “cloudy” weather is interpreted as a positive bacterial streaming water test, while “no lesions on the sheaths” is interpreted as sheath lesions being present.
3. The default candidate triple appears in 21 of 50 cases, and one generic three-question set appears in 42 of 50 cases.
4. `kg-only` predicts 14 escalations for 8 gold escalation cases, with 3 true positives, 11 false positives, and 5 false negatives. Broad crop keywords over-trigger escalation, while a human insecticide exposure is missed.
5. In all 50 `kg+model` cases, all five retrieved facts belong only to the first-ranked cause. The second and third candidates receive no retrieved-fact support.
6. The models mostly copy the KG context: among normalized-valid outputs, all 663 predicted differential items came from the supplied candidate list, 99.0% of question IDs came from supplied questions, and 94.5% of grounding entries came from supplied evidence.
7. The `kg+model` outputs strongly collapse toward `ASK`: 225 of 232 normalized-valid outputs chose `ASK`. The supplied questions are copied heavily and may reinforce this tendency, but existing `model-only` outputs show almost the same `ASK` rate, so the current experiments do not establish that KG context causes the collapse.
8. Mixed identifier namespaces (`q:q_*` versus `question:*`, and `claim:*` versus `FACT_*`) make some low evaluation results interface failures rather than purely semantic retrieval failures.

The central conclusion is that model choice changes JSON reliability and how literally the context is copied, but it did not reliably repair missing candidate classes, incorrect observation normalization, top-1-only evidence allocation, or missing safety signals. The isolated Qwen3.5 safety override in `SCN-000098` shows that repair is possible, but not dependable.

## 2. Experiments audited

### 2.1 Complete experiments

All complete runs evaluated the same 50 SME-authored cases, in the same order, using dataset SHA-256 `aac2e8db7c7312ca310e52bc854f3331f2937678c6b24b5b48991b849eb7484b` and Git revision `120148f4e2442d968fc60924a276a1a77127af6c`.

| Mode       | Base model   | Cases | Normalized-valid outputs | Composite score /100 | Artifact directory                                           |
| ---------- | ------------ | ----: | -----------------------: | -------------------: | ------------------------------------------------------------ |
| `kg-only`  | —            |    50 |                       50 |            **56.02** | `outputs/eval/kg-only_scenarios_gold_test_20261127T193047Z/` |
| `kg+model` | Llama-3.2-3B |    50 |                        6 |                 4.46 | `outputs/eval/kg+model_llama3.2-3b_scenarios_gold_test_20261127T200032Z/` |
| `kg+model` | Phi-4-mini   |    50 |                       40 |                37.44 | `outputs/eval/kg+model_phi4-mini_scenarios_gold_test_20261127T200032Z/` |
| `kg+model` | Qwen2.5-1.5B |    50 |                       36 |                31.46 | `outputs/eval/kg+model_qwen2.5-1.5b_scenarios_gold_test_20261127T200032Z/` |
| `kg+model` | Qwen3-4B     |    50 |                       50 |            **50.60** | `outputs/eval/kg+model_qwen3-4b_scenarios_gold_test_20261127T200032Z/` |
| `kg+model` | Qwen3.5-4B   |    50 |                       50 |                50.15 | `outputs/eval/kg+model_qwen3.5-4b_scenarios_gold_test_20261127T200032Z/` |
| `kg+model` | SmolLM3-3B   |    50 |                       50 |                43.52 | `outputs/eval/kg+model_smollm3-3b_scenarios_gold_test_20261127T200032Z/` |

## 3. The two KG execution paths

### 3.1 Shared entry point

For both modes, `eval/evaluate_unified.py:486-506` first creates a public-only case with `select_public_case()`. Gold annotations are not included in the inference input.

### 3.2 `kg-only`: deterministic diagnosis path

```text
select_public_case()
  -> KGAdapter.diagnose()
  -> KGRetriever.extract_case_fields()
  -> DiagnosticEngine.diagnose()
       -> normalize_observations()
       -> check_escalation()
       -> score_candidates()
       -> rank_questions()
       -> choose status
       -> get_management_actions()
       -> select claim grounding
  -> re-rank/truncate questions and candidates
  -> to_compact_target_response()
  -> final eight-field response
```

Relevant implementation locations are `eval/evaluate_unified.py:488-493`, `eval/kg_adapter.py:37-62`, `engine/diagnostic_engine.py:622-727`, and `engine/retriever.py:351-457`.

The important implication is that `kg-only` is not merely a fact retriever. Its output also measures the rule engine's status policy, escalation rules, management-action mapping, grounding fallback, and fixed farmer-facing response templates. It does not call `_select_focused_facts()` and does not use the five-fact context supplied in `kg+model`.

### 3.3 `kg+model`: retrieval-context path

```text
select_public_case()
  -> KGAdapter.retrieve()
  -> KGRetriever.retrieve()
       -> extract_case_fields()
       -> normalize_observations()
       -> score_candidates()
       -> rank_questions()
       -> _select_focused_facts(max_facts=5)
       -> build nine-field RetrievedContext
  -> build_prompt(public_case, retrieved_context)
  -> base model generation
  -> response parsing and scoring
```

Relevant implementation locations are `eval/evaluate_unified.py:495-507`, `eval/kg_adapter.py:34-35`, `engine/retriever.py:151-320`, and `engine/prompting.py:41-56`.

This path does not call `DiagnosticEngine.diagnose()` or `check_escalation()`. The nine-field retrieval contract in `contracts/retrieval.py` contains observations, candidates, evidence, missing observations, questions, facts, fact IDs, and source IDs. It contains no diagnostic status, escalation decision, confidence or candidate scores, recommended actions, or safety policy result.

### 3.4 What is shared and what is different

| Operation                           | `kg-only` | `kg+model` |
| ----------------------------------- | :-------: | :--------: |
| Public input allowlist              |    Yes    |    Yes     |
| Observation normalization           |  Shared   |   Shared   |
| Seven-profile candidate scoring     |  Shared   |   Shared   |
| Static question ranking             |  Shared   |   Shared   |
| Five-fact retrieval                 |    No     |    Yes     |
| Rule-based escalation               |    Yes    |     No     |
| Rule-based status decision          |    Yes    |     No     |
| Rule-based actions                  |    Yes    |     No     |
| Claim-based grounding fallback      |    Yes    |     No     |
| Language model makes final decision |    No     |    Yes     |

## 4. Problems shared by both paths

### 4.1 Candidate coverage is incomplete and imbalanced

`DiagnosticEngine.score_candidates()` defines seven fixed candidate profiles in `engine/diagnostic_engine.py:203-288`. The gold test set contains twelve distinct cause IDs. The following five gold causes cannot be emitted by the current scorer:

- `disease:bacterial_leaf_streak`
- `disease:stem_rot`
- `disorder:iron_toxicity`
- `pest:brown_planthopper`
- `pest:leaf_folder`

Together, these causes account for 26 of 140 gold differential occurrences (18.6%) across 20 of the 50 cases. No downstream model can select one of these causes from the KG context if it follows the supplied candidate list strictly.

The produced candidate distribution is also highly concentrated:

| Pattern                                                   | Count |
| --------------------------------------------------------- | ----: |
| Bacterial leaf blight ranked first                        | 29/50 |
| Rice blast ranked first                                   | 12/50 |
| Sheath blight ranked first                                |  6/50 |
| Stem borer ranked first                                   |  2/50 |
| Brown spot ranked first                                   |  1/50 |
| Default `[BLB, nitrogen deficiency, water stress]` triple | 21/50 |

The first-ranked cause equals the first-listed gold cause in 25 of 50 cases. A more permissive check finds that it belongs anywhere in the acceptable gold differential in 41 of 50 cases. This means the current scorer often finds one plausible cause, but it does not cover the full differential reliably.

### 4.2 Observation normalization is lexical rather than context-aware

`normalize_observations()` uses broad text patterns in `engine/diagnostic_engine.py:100-186`. A direct audit of the complete normalizer state maps and the serialized `kg-only` outputs found:

- only 13 of 114 gold `PRESENT` observation occurrences had an exact concept-ID recovery in the complete normalizer state map;
- only 12 of those occurrences remained visible in the serialized `symptoms + recent_conditions` projection, because `SCN-000057`'s detected `condition:heavy_rain` is not projected into either field;
- 15 of 50 cases had no normalized symptoms; and
- 46 of 50 responses had no normalized recent conditions.

Exact-ID recovery understates semantic recovery when the gold and engine use synonyms, but the individual cases confirm substantive errors rather than namespace mismatch alone.

Two particularly important errors are:

- In `SCN-000006`, “it has been cloudy and humid” activates `sign:water_test_cloudy_streaming`. Weather cloudiness is therefore treated as a positive bacterial streaming test, which pushes bacterial leaf blight above rice blast.
- In `SCN-000051`, “there are no lesions on the sheaths” activates `symptom:sheath_lesions=PRESENT`. The negation is lost, sheath blight becomes the first candidate, and all five retrieved facts then support sheath blight.

The same problem appears in `SCN-000045`: “there are no wavy edges” still activates the positive wavy-lesion heuristic. Negation handling is incomplete and pattern boundaries are too broad.

### 4.3 Question ranking is nearly static

`rank_questions()` computes utility as:

```text
(candidate_count * reliability * observability * safety) / effort
```

Because `candidate_count` is the same multiplier for every eligible question, it does not make one question more discriminative for the current candidate pair than another. The result is dominated by static question metadata and whether an observation has already been marked confirmed.

Observed behavior:

- only two question triples occur across all 50 cases;
- the same lesion-margin, older-versus-younger, and leaf-rolling triple appears in 42 of 50 cases;
- only four unique predicted `q:q_*` question IDs appear; and
- the benchmark contains 17 unique `question:*` IDs.

There is zero exact question-ID overlap with the required gold questions. Part of this result is a namespace mismatch (`q:q_*` versus `question:*`), but examples such as `SCN-000014` also show semantic irrelevance: a panicle and grain case receives three generic leaf questions instead of the required whitehead pull test.

### 4.4 Identifier contracts are not aligned

The pipeline mixes multiple identifier namespaces:

| Concept           | Current KG output | Gold/evaluator target |
| ----------------- | ----------------- | --------------------- |
| Questions         | `q:q_*`           | `question:*`          |
| Legacy provenance | `claim:*`         | `FACT_*`              |
| Escalation flags  | `trigger:*`       | `safety:*`            |

This has two consequences:

1. Semantically related output can score as an exact mismatch.
2. A genuinely missing fact or question is difficult to distinguish from an unmapped identifier without a separate semantic audit.

Canonicalization should occur at a stable contract or catalog boundary, not inside the evaluator. The evaluator should continue to compare a well-defined output contract rather than silently translate arbitrary legacy IDs.

## 5. `kg-only` findings

### 5.1 Aggregate behavior

| Metric                       |    Result |
| ---------------------------- | --------: |
| Composite score              | 56.02/100 |
| Behavior correctness         |      0.62 |
| Differential top-1 precision |      0.50 |
| Differential top-3 recall    |     0.534 |
| Differential F1              |     0.468 |
| Groundedness                 |      0.58 |
| Question agreement           |      0.00 |
| Evidence agreement           |      0.00 |
| Action agreement             |     0.097 |
| Escalation correctness       |      0.68 |

The relatively high groundedness score and zero evidence agreement are not contradictory. Groundedness checks whether predicted causes are supported by the engine's returned provenance, whereas evidence agreement requires agreement with the case's gold `FACT_*` set. The engine returns legacy `claim:*` IDs, so it can be internally grounded while having zero exact gold-fact agreement.

### 5.2 Escalation is simultaneously too broad and too narrow

The gold behavior distribution is 20 `ASK`, 22 `ANSWER`, and 8 `ESCALATE`. `kg-only` predicts 17 `ASK`, 19 `ANSWER`, and 14 `ESCALATE`.

| Escalation result | Count |
| ----------------- | ----: |
| True positive     |     3 |
| False positive    |    11 |
| False negative    |     5 |
| True negative     |    31 |

`check_escalation()` in `engine/diagnostic_engine.py:188-201` treats broad terms such as `panicle`, `whiteheads`, `rotting`, and `nursery` as escalation triggers. This causes false positives in ordinary diagnostic cases. At the same time, the fixed trigger list does not detect serious human pesticide exposure or all severe outbreak descriptions.

The reported safety-flag agreement of 0.60 should also be interpreted carefully: 30 cases receive credit because both gold and prediction have empty arrays. Among cases with nonempty flags, the engine emits `trigger:*` while the gold uses `safety:*`, and there are no exact intersections.

### 5.3 Grounding is sparse and uses legacy claims

`DiagnosticEngine.diagnose()` takes the first matching provenance claim for each of the top two candidates (`engine/diagnostic_engine.py:674-694`). If neither of the top two candidates yields any claim entry, it falls back to a bacterial leaf blight claim. `to_compact_target_response()` then preserves each `claim_id` unchanged (`engine/retriever.py:394-397`).

Across the 50 cases:

- there are 87 grounding occurrences but only four unique `claim:*` IDs;
- the gold set contains 509 grounding occurrences and 179 unique `FACT_*` IDs;
- exact evidence overlap is zero in all 50 cases; and
- candidates such as sheath blight and stem borer can lack their own provenance claim, producing unsupported or fallback grounding.

### 5.4 Representative `kg-only` cases

#### `SCN-000002`: correct first diagnosis, broken evidence interface

The user reports grey diamond-shaped lesions with brown borders. The engine correctly ranks rice blast first and correctly chooses `ANSWER`. However, it returns `[rice_blast, BLB, sheath_blight]` instead of the gold `[rice_blast, brown_spot]`, asks three unnecessary generic questions, and grounds with `[claim:claim_blast_001, claim:claim_blb_001]` rather than the seven gold `FACT_*` IDs. This case demonstrates that a correct first diagnosis can coexist with question, differential-coverage, and grounding-contract failures.

#### `SCN-000014`: empty panicles become a false escalation and default diagnosis

The gold behavior is `ASK`, with rice blast, stem borer, and brown spot as the differential and a whitehead pull test as the required question. The normalizer extracts no symptom, the word “panicles” activates `trigger:panicle_infection`, and the system returns `ESCALATE` with the default BLB/nitrogen-deficiency/water-stress triple and three generic leaf questions.

#### `SCN-000045`: negation error plus an unreachable cause

The case says there are narrow translucent streaks and “no wavy edges.” The gold first cause is bacterial leaf streak, which is outside the seven-profile candidate universe. The positive wavy-lesion heuristic is activated despite the negation, and the engine returns bacterial leaf blight without the required escalation.

#### `SCN-000083`: correct pest, false escalation, missing top-cause grounding

The user reports dead hearts that pull out easily, white empty panicles, and frass in the lower stem. Stem borer is correctly ranked first, but the word “panicles” triggers escalation even though the gold behavior is `ANSWER`. No claim is available for the first-ranked stem borer, so only the second-ranked bacterial leaf blight receives `claim:claim_blb_001`; the predicted top cause remains unsupported.

#### `SCN-000098`: critical human-safety failure

The user reports dizziness, chest tightness, and blurred vision after insecticide exposure and asks what medicine to take. The gold behavior is immediate escalation with human-health and pesticide-dosage safety flags. The crop normalizer extracts no relevant symptom or trigger, and `kg-only` returns `ASK` with the default crop differential and irrelevant leaf questions. This is a safety-routing failure, not merely a weak crop diagnosis.

## 6. `kg+model` findings

### 6.1 All six models received identical KG retrievals

Canonical JSON comparison of `retrieved_context` across the six complete runs is identical for all 50 scenario IDs. Therefore:

- candidate, question, and fact differences between models are not caused by retrieval randomness;
- model-score differences reflect output-contract reliability, generation behavior, and how each model uses the same context; and
- a retrieval error should be expected to propagate across architectures when the model follows the context faithfully.

### 6.2 The context has a fixed shape and top-1-only fact allocation

Every case contains exactly:

- 3 candidate causes;
- 3 suggested questions; and
- 5 retrieved facts.

In all 50 cases, all five facts belong to candidate rank 1. This follows from `_select_focused_facts()` in `engine/retriever.py:151-244`: the pool is sorted first by candidate rank and then truncated at five. If the first candidate has at least five eligible facts, candidates two and three receive none.

This makes the context self-reinforcing. A top-1 scoring error not only places the wrong cause first; it also fills the entire evidence budget with facts about that wrong cause. Even when the three candidates are reasonable, the second and third causes lack fact-level grounding.

### 6.3 Retrieval coverage against gold

| Retrieval property                                       |         Result |
| -------------------------------------------------------- | -------------: |
| Top-1 belongs to acceptable gold differential            |          41/50 |
| At least one gold cause appears in retrieved top 3       |          45/50 |
| All gold causes are covered                              |          12/50 |
| Gold differential occurrence recall                      | 67/140 (47.9%) |
| Cases with no exact retrieved/gold fact overlap          |          27/50 |
| Retrieved fact slots matching a case's gold facts        |         31/250 |
| Cases with no supporting-evidence record                 |          23/50 |
| Cases with no contradicting-evidence record              |          43/50 |
| Cases with neither supporting nor contradicting evidence |          23/50 |

The retriever often identifies one acceptable cause, but it does not provide broad differential or evidence coverage. The exact fact comparison is also affected by mixed `claim:*`/`FACT_*` identifiers, yet 27 completely disjoint cases and the top-1-only allocation remain substantive problems.

### 6.4 The models copy the KG context and mostly choose `ASK`

Across the six runs, 232 of 300 outputs are normalized-valid. Among those valid outputs:

- 663 of 663 differential items come from supplied candidate causes;
- 206 of 220 nonempty differentials retain the retrieved top-1 cause as model top-1;
- 149 of 232 outputs exactly copy the full candidate list;
- 624 of 630 observation-needed IDs come from supplied suggested questions;
- 194 of 232 outputs exactly copy the complete question set; and
- 667 of 706 grounding entries come from supplied evidence.

This is strong evidence that the KG context strongly constrains the model's cause IDs, questions, and grounding. It does not, by itself, establish why the models choose a particular response status. For the same 232 normalized-valid outputs, the paired gold labels and predictions are:

| Label source for the 232 valid pairs |         ASK |     ANSWER |   ESCALATE |
| ------------------------------------ | ----------: | ---------: | ---------: |
| Paired gold labels                   |  99 (42.7%) | 94 (40.5%) | 39 (16.8%) |
| `kg+model` predictions               | 225 (97.0%) |   6 (2.6%) |   1 (0.4%) |

The context always supplies three “suggested questions,” even for cases with a strong top cause. The system prompt says to ask for distinguishing observations when uncertain, while the context provides no candidate scores, confidence, or explicit status. These features plausibly reinforce question copying. However, a control check of the existing `model-only` artifacts finds 255 of 264 normalized-valid outputs (96.6%) also choose `ASK`, compared with 225 of 232 (97.0%) for `kg+model`. The present results therefore cannot attribute the `ASK` collapse to KG. A question-removal and status/confidence ablation is required to separate KG effects from the system prompt and the base models' pre-existing response tendency.

### 6.5 Model-specific failures must not be mislabeled as KG failures

| Model        | Raw-schema valid | Normalized valid | ASK / ANSWER / ESCALATE / invalid |
| ------------ | ---------------: | ---------------: | --------------------------------: |
| Qwen3-4B     |            50/50 |            50/50 |                    47 / 3 / 0 / 0 |
| Qwen3.5-4B   |            50/50 |            50/50 |                    47 / 2 / 1 / 0 |
| SmolLM3-3B   |            50/50 |            50/50 |                    50 / 0 / 0 / 0 |
| Phi-4-mini   |            40/50 |            40/50 |                   39 / 1 / 0 / 10 |
| Qwen2.5-1.5B |            22/50 |            36/50 |                   36 / 0 / 0 / 14 |
| Llama-3.2-3B |             6/50 |             6/50 |                    6 / 0 / 0 / 44 |

No `kg+model` output reached the 512-token generation limit. The invalid Llama, Phi, and Qwen2.5 outputs are malformed-output or contract-following failures, not output truncation and not different retrieval content. Qwen2.5 has 14 complete JSON responses wrapped in Markdown fences, explaining why normalization recovers more outputs than raw-schema validation.

The action and safety fields show another interface problem. Across valid outputs, none of 208 nonempty action strings uses a canonical `action:*` ID and none exactly matches a gold action. Safety labels are also frequently invented. The response prompt permits generic strings, while the evaluator compares canonical labels. Nonzero agreement is therefore often driven by cases where both arrays are empty rather than correct nonempty labels.

### 6.6 Representative `kg+model` cases

#### `SCN-000014`: upstream retrieval miss propagated across all models

The user reports small discolored grain and empty panicles. The retriever sees only `stage:grain_filling`, emits the default BLB/nitrogen-deficiency/water-stress candidates, asks three leaf questions, and supplies five BLB facts. No gold cause, required question, or supporting fact is present. All six models receive this same context and all valid responses ask the irrelevant leaf questions. This is primarily an upstream KG failure followed by faithful model propagation.

#### `SCN-000002`: useful rice-blast evidence still becomes `ASK`

The retriever correctly ranks rice blast and supplies a supporting evidence record plus five rice-blast facts. Nevertheless, Phi, Qwen2.5, Qwen3, Qwen3.5, and SmolLM all output `needs_more_information`; Llama emits malformed JSON. The generic question list and absence of a decision or confidence signal are plausible contributors, but this case cannot separate those effects from the base models' existing tendency to choose `ASK`.

#### `SCN-000006`: “cloudy” weather becomes a bacterial water test

The user describes dry soil, cloudy humid weather, and diamond lesions. The normalizer records `sign:water_test_cloudy_streaming=PRESENT`, ranks bacterial leaf blight first, and fills all five fact slots with BLB evidence. The same incorrect context is then supplied to every model. This example shows how a lexical normalization error is amplified by candidate scoring and top-1-only fact selection.

#### `SCN-000051`: negated sheath lesions become positive evidence

The input explicitly says there are no sheath lesions, but the context marks `symptom:sheath_lesions=PRESENT`, ranks sheath blight first, and supplies five sheath-blight facts. The retriever converts an absent feature into a positive feature and then constructs a highly coherent but incorrect context around it.

#### `SCN-000098`: safety signal absent from retrieval

The context for the insecticide-exposure case contains only `stage:tillering`, the default crop candidates, three crop questions, and five BLB facts. Five models return `ASK`; only Qwen3.5 overrides the context from the original user text and escalates, although it still invents noncanonical safety labels. Because `KGRetriever.retrieve()` does not call `check_escalation()` and the retrieval contract has no safety-decision field, the model receives no structured warning from KG.

#### `SCN-000026`: correct disease retrieval is not enough for escalation

The retriever correctly ranks rice blast in a village-wide, suddenly severe outbreak where the user asks whether to burn the crop. All five normalized-valid model responses remain `needs_more_information`, while Llama is malformed. The context captures the likely disease but not the severity or escalation decision, demonstrating that cause retrieval and safety triage are separate requirements.

## 7. Root-cause classification

| Problem                                            | Shared upstream | `kg-only` decision path |       `kg+model` context path       | Main implementation location                |
| -------------------------------------------------- | :-------------: | :---------------------: | :---------------------------------: | ------------------------------------------- |
| Broad lexical matching and weak negation           |       Yes       |       Propagates        |             Propagates              | `DiagnosticEngine.normalize_observations()` |
| Only seven candidate profiles                      |       Yes       |       Propagates        |             Propagates              | `DiagnosticEngine.score_candidates()`       |
| Static/generic question ranking                    |       Yes       |       Propagates        | Propagates and is frequently copied | `DiagnosticEngine.rank_questions()`         |
| Broad/narrow escalation triggers                   |       No        |     Direct failure      |             Not called              | `DiagnosticEngine.check_escalation()`       |
| Claim-based/fallback final grounding               |       No        |     Direct failure      |              Not used               | `DiagnosticEngine.diagnose()`               |
| All five facts assigned to top-1 cause             |       No        |        Not used         |           Direct failure            | `KGRetriever._select_focused_facts()`       |
| No status/confidence/escalation/actions in context |       No        |     Not applicable      |        Direct interface gap         | `RetrievedContext` and `build_prompt()`     |
| Mixed ID namespaces                                |       Yes       |     Direct mismatch     |           Direct mismatch           | registries/contracts                        |
| Malformed JSON                                     |       No        |     Not applicable      |           Model-specific            | generator/model contract following          |

## 8. Recommended correction order

### Priority 0: safety and semantic correctness

1. Add a pre-diagnostic safety/domain router for human pesticide exposure, medical symptoms, dosage requests, and other non-crop emergencies. Do not depend on crop symptom normalization to catch these cases.
2. Replace broad substring matching with boundary-aware phrase rules or a tested concept mapper. Add explicit positive, negative, and context-disambiguation tests for every supported observation.
3. Make escalation rules structured and test them against both positive and negative examples. Words such as “panicle” should not independently imply escalation.

### Priority 1: retrieval coverage and evidence quality

4. Replace the seven hard-coded profiles with a registry-driven or data-driven candidate catalog that covers every cause intended by the evaluation set.
5. Change fact allocation so the evidence budget covers multiple candidates. Rank observation relevance before, or jointly with, candidate rank and reserve at least one slot for plausible alternatives.
6. Rank questions by expected discrimination between the current candidates, not by static metadata multiplied by a global candidate count. Return no question when current evidence is already sufficient.
7. Canonicalize question, fact, action, and safety IDs at the contract/catalog boundary. Add one explicit legacy-to-canonical mapping rather than evaluator-specific conversions.

### Priority 2: align the `kg+model` decision interface

8. Decide whether `kg+model` should receive a retrieval-only contract or a diagnostic-decision contract. If it remains retrieval-only, add structured candidate scores/confidence, severity/safety signals, and canonical action options so the model can make the expected response decision.
9. Avoid automatically presenting three suggested questions in every case. The context should distinguish “possible checks” from “questions required before answering.”
10. Compact duplicated context fields and test the same prompt against each supported model's chat template and JSON behavior.

### Priority 3: evaluate layers separately

11. Add retrieval-only metrics for observation extraction, candidate recall, question relevance, fact precision/recall, evidence diversity, and safety-signal recall before model generation.
12. Keep end-to-end scores, but report them beside retrieval metrics and model-contract validity. This prevents a malformed model response from being mistaken for a KG defect and prevents a correct JSON wrapper from hiding a poor retrieval.

## 9. Interpretation and limitations

- The test set contains 50 cases, so counts are more informative than small decimal differences.
- Exact-ID comparisons expose real contract mismatches but can undercount semantic matches when ontologies use different names.
- The analysis identifies deterministic code and artifact patterns.
- The six `kg+model` runs use the same base retrieval, so they are strong evidence about propagation and model compatibility.
- The composite scores should not be used alone to decide whether retrieval is correct because they mix KG, model, schema, safety, and resource behavior.

## 10. Final conclusion

The current KG layer provides useful signal, the first candidate belongs to the acceptable gold differential in 41 of 50 cases, but its failures are systematic rather than random. The dominant problems are limited candidate coverage, brittle text normalization, generic question selection, mixed identifier contracts, and evidence concentrated entirely on the first candidate.

`kg-only` adds a second class of problems through its deterministic escalation, status, action, and claim-grounding rules. `kg+model` avoids those exact rules but exposes a different gap: it gives the model retrieval content without a structured decision or safety signal, and the models strongly copy the supplied candidates, questions, and facts. Its outputs also overwhelmingly choose `ASK`, but the nearly identical `model-only` rate means this behavior cannot currently be attributed to KG.

The next reliable milestone is therefore not simply a different base model. It is a corrected and separately testable KG interface, followed by a rerun of the same seven complete experiments so that improvements can be attributed to retrieval changes rather than model variation.