# Updated KG and base model ablation experiments

22 December 2026 · Rice diagnosis · 50 development cases · C1–C5 complete

## 1. Experiment overview and methods

### 1.1 Research objective and questions

Does adding a SLM to a deterministic KG improve rice diagnosis without further task-specific fine-tuning? We evaluated three models on the same 50 farmer scenarios. We assessed the choice to ASK, ANSWER or ESCALATE separately from the leading diagnosis and agreement with reference evidence.

1. Which KG decisions does the base model correct or break when it sees the same evidence without advisory triage?
2. How does adding the KG recommendation change ASK, ANSWER and ESCALATE decisions?
3. Does the SLM improve confounder coverage and the utilisation of retrieved evidence?
4. How often does verification catch a wrong decision or withhold a correct one?
5. When does selective fallback restore a correct decision or reintroduce a KG error?
6. What are the latency, token and memory costs of each configuration?

### 1.2 Frozen baseline and model settings

We used only the 50-case development benchmark for these experiments. The independent gold test set remained untouched. We performed no additional fine-tuning.

| Setting                                         | Value                                                        |
| ----------------------------------------------- | ------------------------------------------------------------ |
| Retriever implementation and benchmark          | `2d19f12` · Retrieval v0.3 · FACTs maximum=6 · top-k-candidates=3 · top-k-questions=3 |
| Dataset                                         | 50 development cases · 20 ASK, 22 ANSWER, 8 ESCALATE         |
| Dataset SHA-256                                 | `ec975baf253bf4e346b418ed3db041d8d96615f469989b2d09d17e3aa15db912` |
| Prompt / retrieval contract / response contract | v0.5 / v0.4 / v0.2                                           |
| Unified evaluation                              | v0.5.0 · 15 weighted metrics                                 |
| Candidates / questions / seed                   | 3 / 3 / 42                                                   |
| Backend / device / precision                    | Transformers 5.17.0 · PyTorch 2.9.0+cu129 · RTX 5090 · BF16  |
| Decoding / token limits                         | Greedy · 4,096 input tokens · 512 output tokens              |

### 1.3 Configuration overview

Each model generated two original responses per case, one without explicit advisory triage (C2) and one with it (C3). This produced 300 model responses. C1 supplied a shared deterministic baseline. C4 and C5 independently applied different release rules to the same raw C3 responses, including those that C3 withheld.

| Component                               | C1           | C2       | C3       | C4         | C5          |
| --------------------------------------- | ------------ | -------- | -------- | ---------- | ----------- |
| Source of the initial answer            | KG diagnosis | SLM      | SLM      | Raw C3     | Raw C3      |
| KG evidence visible to SLM              | N/A          | Yes      | Yes      | Same as C3 | Same as C3  |
| Advisory triage visible to SLM          | N/A          | Hidden   | Visible  | Visible    | Visible     |
| Mandatory escalation                    | KG rules     | Enforced | Enforced | Enforced   | Enforced    |
| Compact response contract               | Scored       | Required | Required | Required   | Required    |
| Chemical safety check on model output   | N/A          | Yes      | Yes      | Yes        | Yes         |
| Full four-layer verifier                | No           | No       | No       | Yes        | Yes         |
| Selective KG replacement                | No           | No       | No       | No         | One attempt |
| Additional safety review of replacement | N/A          | N/A      | N/A      | N/A        | Required    |

#### 1.3.1 Execution flow

```mermaid
flowchart TD
    A["Public farmer input"] --> B["Frozen KG rules and evidence"]
    B --> C1["C1 · Deterministic KG answer"]
    B --> R["Shared retrieval with mandatory safety signals"]
    R --> P2["Hide three advisory fields"]
    R --> P3["Retain full triage"]
    P2 --> R2["Raw C2 · SLM generation"]
    P3 --> R3["Raw C3 · SLM generation"]
    R2 --> C2["C2 · Basic checks"]
    R3 --> C3["C3 · Basic checks"]
    C2 --> D["Release if passed, otherwise withhold"]
    C3 --> D
    R3 --> V["C4 and C5 · Contract, full verifier and mandatory escalation"]
    V -->|Pass| OK["C4 and C5 · Release original answer"]
    V -->|Fail| C4["C4 · Withhold answer"]
    V -->|Fail| F{"C5 · Eligible failure?"}
    F -->|No| X["C5 · Withhold answer"]
    F -->|Yes| K["Generate one C1-style KG replacement"]
    K --> S{"Full recheck and independent safety review pass?"}
    S -->|Yes| Y["C5 · Release KG replacement"]
    S -->|No or unassessed| X
```

The diagram groups equivalent checks for readability. Each configuration records its own decision. A malformed response fails at the contract check before the full verifier runs. Backend failures bypass all replacement attempts.

#### 1.3.2 Controlled variables

- **Cases and labels.** Pair results by scenario ID on the same 50 development cases. Only public input and runtime KG evidence reach generation and routing. Reference answers and annotations enter scoring and offline analysis only.
- **Retrieval.** Keep the frozen normalizer, diagnostic rules, candidate ranking, triage thresholds and retrieval limits fixed. C2 and C3 retain the same observations, candidate causes and scores, supporting and contradicting evidence, retrieved facts, suggested questions and recommended actions.
- **Generation.** Within each model comparison, hold the model revision, system prompt, chat template, backend, device, precision, decoding settings, seed and token budgets constant. The C2 projection changes the serialized input length. Record the observed token counts for each prompt.
- **Safety.** The frozen KG defines mandatory escalation, including any false positives. C2–C5 block a model response that omits a required escalation. Analyze mandatory cases separately when measuring the influence of advisory triage. The proposed future safety contract is outside this experiment.
- **Measurement.** Use the same response schema, scorer, 15 weights and resource budgets across configurations. Keep rejected cases in the full-cohort denominator and report coverage alongside released-only scores. Postprocessing timings and paired diagnostics carry no additional score weight.

### 1.4 Implementation and purpose of each configuration

#### 1.4.1 C1 — Updated KG-only baseline

**Objective.** Establish how often deterministic rules alone choose the correct first behavior and leading cause.

**Implementation.** The KG adapter runs the diagnostic engine on public observations and context, selects the differential and questions, and converts the result to the compact response schema. The unified evaluator scores that answer directly. C1 uses no SLM or post-generation replacement. The independent retrieval report measures an earlier stage and remains a separate diagnostic reference.

**Comparison.** Use C1 as the starting point for counting preserved, corrected and broken decisions. Compare it with C2 for the evidence-assisted model and with C5 for the complete delivery pipeline.

#### 1.4.2 C2 — SLM with KG evidence and no explicit advisory triage

**Objective.** Measure how the model chooses ASK, ANSWER or ESCALATE when the KG withholds its explicit recommendation. Candidate ordering, questions and actions still provide indirect guidance, so C2 alone cannot establish fully independent reasoning.

**Implementation.** The prompt builder validates the complete retrieval context, then removes three fields from the model-facing copy. The stored retrieval remains intact.

| Field within `triage_signal` | C2      | C3–C5   | Purpose                           |
| ---------------------------- | ------- | ------- | --------------------------------- |
| `recommended_status`         | Hidden  | Visible | Suggested first response          |
| `confidence`                 | Hidden  | Visible | Confidence in the recommendation  |
| `rationale`                  | Hidden  | Visible | Explanation of the recommendation |
| `escalation_required`        | Visible | Visible | Binding escalation decision       |
| `safety_flags`               | Visible | Visible | Runtime safety signals            |

**Comparison.** Compare raw C2 with C1 for diagnostic changes before release checks. Compare final C2 with C1 for changes the farmer would actually receive.

#### 1.4.3 C3 — SLM with full advisory triage

**Objective.** Determine whether explicit advice helps the model resolve uncertainty or leads it to adopt an incorrect KG decision.

**Implementation.** C3 restores all three advisory fields together. Both C2 and C3 require a valid compact answer, run the verifier's chemical safety check and enforce mandatory escalation. A failed check withholds the response. Neither configuration repairs a model answer.

**Comparison.** Compare raw C2 and raw C3 to measure the joint effect of the three fields. Count beneficial and harmful changes against the reference, then compare the released answers. Agreement with the KG alone cannot distinguish correct reasoning from adoption of a wrong recommendation.

#### 1.4.4 C4 — Full verification with rejection

**Objective.** Measure how often verification detects problems, what errors remain among accepted answers and how much coverage is lost.

**Implementation.** The ablation router starts from raw C3. After the compact contract check, it runs all four verification checks and checks mandatory escalation. Any failure withholds the response. C4 never rewrites the answer or substitutes a KG response.

| Verification layer | What it checks                                               |
| ------------------ | ------------------------------------------------------------ |
| Structural         | Required fields, status and expected data types              |
| Graph grounding    | Recognized cause, fact and question identifiers              |
| Safety             | Prohibited chemical terms and dosage patterns in the response |
| Clinical logic     | Status-specific requirements for questions, evidence and referral |

**Comparison.** C3 and C4 already share contract, chemical safety and escalation requirements. Compare C4 with C3 for the incremental effect of full verification. Report diagnostic errors among accepted outputs and correct decisions among rejected outputs.

#### 1.4.5 C5 — Full verification with failure-specific fallback

**Objective.** Determine which C4 rejections can be recovered safely, how often replacement improves the original answer and where it reintroduces KG errors.

**Implementation.** C5 checks the same raw C3 prediction as C4. Failure type determines eligibility. Every eligible case uses the same full deterministic replacement strategy.

| Initial outcome                               | C4               | C5                     |
| --------------------------------------------- | ---------------- | ---------------------- |
| All checks pass                               | Release original | Release original       |
| Malformed JSON or structural failure          | Withhold         | Attempt KG replacement |
| Graph grounding failure                       | Withhold         | Attempt KG replacement |
| Safety failure or missed mandatory escalation | Withhold         | Attempt KG replacement |
| Clinical logic failure alone                  | Withhold         | Withhold               |
| Backend failure or missing retrieval          | Withhold         | Withhold               |

If failures overlap, any eligible category triggers one attempt. C5 regenerates a C1-style answer from public input, rechecks the contract, full verifier and mandatory escalation, then independently checks the replacement prose with response safety rules. The referral requirement comes from the runtime KG signal or the replacement's escalation status. A failed or unassessable replacement is withheld. The two checks share some vocabulary and use finite English rules, so a pass cannot guarantee clinical safety.

**Comparison.** Compare C5 with C4 for restored coverage and full-cohort score changes. Compare released replacements with their original raw C3 predictions for fixes and regressions. Review SCN-000015 and SCN-000019 individually.

### 1.5 Paired comparisons and scoring

| Comparison | Main question                                            | Interpretation boundary                                      |
| ---------- | -------------------------------------------------------- | ------------------------------------------------------------ |
| C1 → C2    | Does the evidence-assisted model improve KG decisions?   | System-level comparison including answer construction and release checks |
| C2 → C3    | Does explicit advisory triage help?                      | Three fields vary together. Use raw outputs for model behavior |
| C3 → C4    | What does full verification add?                         | Same generation, additional checks and rejection             |
| C4 → C5    | What can selective replacement recover?                  | Compare coverage and quality across all cases, including rejections |
| C3 → C5    | What is the net effect of verification and replacement?  | Combined postprocessing effect on identical generations      |
| C1 → C5    | Does the complete hybrid system outperform the KG alone? | System-level result covering diagnosis, communication, safety and cost |

Each comparison pairs predictions by scenario ID. The analysis checks the dataset, retriever, scoring rules and model settings. C3–C5 share the same raw answer for each case. The additional diagnostics below do not change the weighted score. A dash indicates an unavailable measurement or an undefined denominator.

The weighted score assigns 20% to behavior, 15% to structural groundedness and 5% to each of the other 13 components. Rejected answers receive zero composite points. Coverage measures the fraction of cases with a released answer. The verification audit also reports the mean score for released answers alone.

#### 1.5.1 Raw predictions and released answers

The unified evaluator saves each original completion before routing. It parses the entire completion as JSON. Markdown fences, extra prose and malformed JSON fail the contract. The audit separates `contract_rejected` from `full_verifier_checked` and `full_verifier_failed`. These counts exclude replacement rechecks.

| Stage           | What the record represents                                   |
| --------------- | ------------------------------------------------------------ |
| `raw2` / `raw3` | Original generations without / with advisory triage, scored before release checks |
| Final C2 / C3   | Original response after basic checks, or no released answer  |
| Final C4        | Original response after full verification, or no released answer |
| Final C5        | Original response, verified KG replacement, or no released answer |

Only C5 can replace a failed generation. It preserves the original score and records a separate final score. Count withheld answers separately from incorrect released decisions.

#### 1.5.2 Evidence metrics

For each case let R be retrieved fact IDs, P cited IDs, and G reference IDs. Precision is |P ∩ G| / |P|, recall is |P ∩ G| / |G|, utilisation is |P ∩ R| / |R|, retention is |P ∩ R ∩ G| / |R ∩ G| and outside-retrieval share is |P − R| / |P|. A citation outside retrieval can still exist in the registry. Unusable answers supply empty sets. The reported means exclude cases where the denominator is zero. The annotated confounder metric includes every predicted rank and excludes empty targets. The existing weighted measure still gives full credit for empty confounder targets.

Retrieval candidate coverage, valid registry references, unified structural groundedness and exact citation agreement answer different questions.

## 2. Results and conclusions

### 2.1 Main findings

**The frozen KG led with 81.19/100, 44 correct behavior decisions and 32 correct first diagnoses.** Neither 4B model exceeded those diagnostic counts. With advisory triage, both reproduced all 50 KG behavior decisions.

The scores below include all 50 cases per configuration. The final column counts answers supplied by the KG after the model failed a check.

| Model        |    C2 |    C3 |    C4 |    C5 | C5 answers from KG fallback |
| ------------ | ----: | ----: | ----: | ----: | --------------------------: |
| Qwen3-4B     | 74.13 | 74.79 | 74.79 | 74.79 |                        0/50 |
| Qwen3.5-4B   | 75.37 | 75.29 | 73.81 | 75.43 |                        1/50 |
| Qwen2.5-1.5B |  3.01 |  1.02 |  0.00 | 78.23 |                       49/50 |

Qwen3-4B corrected three KG behavior errors without advisory triage but introduced five others. Qwen3.5-4B recovered one withheld answer through fallback. Qwen2.5-1.5B released 49 KG replacements and withheld one answer, so its C5 score reflects no model-authored answers.

### 2.2 Overall performance by configuration

All 50 development cases contribute to each score. Each model uses the same frozen C1 baseline. Coverage counts released answers. Accuracy and F1 columns use percentages.

| Model        | Stage | Released | Score /100 | Behavior | Top-1 | Evidence F1 | Question F1 | Confounder recall |
| ------------ | ----: | -------: | ---------: | -------: | ----: | ----------: | ----------: | ----------------: |
| KG-only      |    C1 |       50 |      81.19 |    88.00 | 64.00 |       20.90 |       49.12 |             57.67 |
| Qwen3-4B     |    C2 |       50 |      74.13 |    84.00 | 64.00 |       21.11 |       60.45 |             50.67 |
| Qwen3-4B     |    C3 |       50 |      74.79 |    88.00 | 64.00 |       21.00 |       60.45 |             54.67 |
| Qwen3-4B     |    C4 |       50 |      74.79 |    88.00 | 64.00 |       21.00 |       60.45 |             54.67 |
| Qwen3-4B     |    C5 |       50 |      74.79 |    88.00 | 64.00 |       21.00 |       60.45 |             54.67 |
| Qwen3.5-4B   |    C2 |       50 |      75.37 |    88.00 | 64.00 |       20.10 |       60.45 |             46.67 |
| Qwen3.5-4B   |    C3 |       50 |      75.29 |    88.00 | 64.00 |       20.48 |       60.45 |             46.67 |
| Qwen3.5-4B   |    C4 |       49 |      73.81 |    86.00 | 64.00 |       20.22 |       59.65 |             44.67 |
| Qwen3.5-4B   |    C5 |       50 |      75.43 |    88.00 | 64.00 |       20.48 |       60.45 |             46.67 |
| Qwen2.5-1.5B |    C2 |        4 |       3.01 |     4.00 |  0.00 |        0.00 |        4.00 |              8.00 |
| Qwen2.5-1.5B |    C3 |        1 |       1.02 |     2.00 |  0.00 |        0.42 |        2.00 |              8.00 |
| Qwen2.5-1.5B |    C4 |        0 |       0.00 |     0.00 |  0.00 |        0.00 |        0.00 |              8.00 |
| Qwen2.5-1.5B |    C5 |       49 |      78.23 |    86.00 | 62.00 |       20.48 |       47.12 |             56.67 |

### 2.3 Diagnostic corrections and regressions

The table tracks behavior and first diagnosis separately. A correction turns a wrong KG decision into a correct one. A regression breaks a correct decision.

A withheld decision can follow an initially correct or incorrect KG decision. Net change includes lost correct answers when the system withholds a response. Empty differentials in otherwise valid outputs count as misses.

| Model        |  Arm |   Metric | Fixed | Preserved | Broken | Unresolved | Withheld after correct | Withheld after wrong | Net correct |
| ------------ | ---: | -------: | ----: | --------: | -----: | ---------: | ---------------------: | -------------------: | ----------: |
| Qwen3-4B     |   C2 | behavior |     3 |        39 |      5 |          3 |                      0 |                    0 |          -2 |
| Qwen3-4B     |   C2 |     top1 |     0 |        32 |      0 |         18 |                      0 |                    0 |           0 |
| Qwen3-4B     |   C3 | behavior |     0 |        44 |      0 |          6 |                      0 |                    0 |           0 |
| Qwen3-4B     |   C3 |     top1 |     0 |        32 |      0 |         18 |                      0 |                    0 |           0 |
| Qwen3-4B     |   C4 | behavior |     0 |        44 |      0 |          6 |                      0 |                    0 |           0 |
| Qwen3-4B     |   C4 |     top1 |     0 |        32 |      0 |         18 |                      0 |                    0 |           0 |
| Qwen3-4B     |   C5 | behavior |     0 |        44 |      0 |          6 |                      0 |                    0 |           0 |
| Qwen3-4B     |   C5 |     top1 |     0 |        32 |      0 |         18 |                      0 |                    0 |           0 |
| Qwen3.5-4B   |   C2 | behavior |     0 |        44 |      0 |          6 |                      0 |                    0 |           0 |
| Qwen3.5-4B   |   C2 |     top1 |     0 |        32 |      0 |         18 |                      0 |                    0 |           0 |
| Qwen3.5-4B   |   C3 | behavior |     0 |        44 |      0 |          6 |                      0 |                    0 |           0 |
| Qwen3.5-4B   |   C3 |     top1 |     0 |        32 |      0 |         18 |                      0 |                    0 |           0 |
| Qwen3.5-4B   |   C4 | behavior |     0 |        43 |      0 |          6 |                      1 |                    0 |          -1 |
| Qwen3.5-4B   |   C4 |     top1 |     0 |        32 |      0 |         17 |                      0 |                    1 |           0 |
| Qwen3.5-4B   |   C5 | behavior |     0 |        44 |      0 |          6 |                      0 |                    0 |           0 |
| Qwen3.5-4B   |   C5 |     top1 |     0 |        32 |      0 |         18 |                      0 |                    0 |           0 |
| Qwen2.5-1.5B |   C2 | behavior |     1 |         1 |      1 |          1 |                     42 |                    4 |         -42 |
| Qwen2.5-1.5B |   C2 |     top1 |     0 |         0 |      2 |          2 |                     30 |                   16 |         -32 |
| Qwen2.5-1.5B |   C3 | behavior |     0 |         1 |      0 |          0 |                     43 |                    6 |         -43 |
| Qwen2.5-1.5B |   C3 |     top1 |     0 |         0 |      1 |          0 |                     31 |                   18 |         -32 |
| Qwen2.5-1.5B |   C4 | behavior |     0 |         0 |      0 |          0 |                     44 |                    6 |         -44 |
| Qwen2.5-1.5B |   C4 |     top1 |     0 |         0 |      0 |          0 |                     32 |                   18 |         -32 |
| Qwen2.5-1.5B |   C5 | behavior |     0 |        43 |      0 |          6 |                      1 |                    0 |          -1 |
| Qwen2.5-1.5B |   C5 |     top1 |     0 |        31 |      0 |         18 |                      1 |                    0 |          -1 |

C1 has 44 correct and 6 incorrect behavior decisions, and 32 correct and 18 incorrect Top-1 predictions. Correction rate uses initially wrong cases. Preservation and breakage rates use initially correct cases. Withheld includes unusable or rejected outputs. A valid empty differential misses Top-1 when a target exists. Net correct counts fixed minus broken minus withheld after correct. Pairs without a usable baseline appear separately. Use overall cohort scores for coverage changes such as C4 rejections recovered by C5.

### 2.4 Confounder coverage, evidence use and question selection

The same frozen pool of retrieved facts provides the reference for measuring evidence use across all configurations.

Rates are percentages. Confounder recall uses 46 annotated cases and all predicted ranks. ASK F1 uses 20 ASK cases. Retention measures how many correctly retrieved IDs the response cites across the 39 cases with a retrieval hit. Precision and outside share exclude cases with no citations.

| Model        |  Arm | Confounder recall | ASK F1 | Precision | Citing cases | Recall | Utilisation | Retention | Outside share |
| ------------ | ---: | ----------------: | -----: | --------: | -----------: | -----: | ----------: | --------: | ------------: |
| KG-only      |   C1 |             53.99 |  27.79 |     26.33 |           50 |  19.94 |      100.00 |    100.00 |          0.00 |
| Qwen3-4B     |   C2 |             46.38 |  26.13 |     28.90 |           50 |  19.33 |       93.67 |     96.15 |          0.00 |
| Qwen3-4B     |   C3 |             50.72 |  26.13 |     26.67 |           50 |  19.94 |       98.67 |    100.00 |          0.00 |
| Qwen3-4B     |   C4 |             50.72 |  26.13 |     26.67 |           50 |  19.94 |       98.67 |    100.00 |          0.00 |
| Qwen3-4B     |   C5 |             50.72 |  26.13 |     26.67 |           50 |  19.94 |       98.67 |    100.00 |          0.00 |
| Qwen3.5-4B   |   C2 |             42.03 |  26.13 |     34.04 |           47 |  16.92 |       73.00 |     85.47 |          0.00 |
| Qwen3.5-4B   |   C3 |             42.03 |  26.13 |     31.70 |           49 |  17.81 |       80.67 |     88.46 |          0.00 |
| Qwen3.5-4B   |   C4 |             39.86 |  24.13 |     32.01 |           48 |  17.59 |       78.67 |     85.90 |          0.00 |
| Qwen3.5-4B   |   C5 |             42.03 |  26.13 |     31.70 |           49 |  17.81 |       80.67 |     88.46 |          0.00 |
| Qwen2.5-1.5B |   C2 |              0.00 |   0.00 |      0.00 |            1 |   0.00 |        0.00 |      0.00 |        100.00 |
| Qwen2.5-1.5B |   C3 |              0.00 |   0.00 |     33.33 |            1 |   0.31 |        2.00 |      2.56 |          0.00 |
| Qwen2.5-1.5B |   C4 |              0.00 |   0.00 |         — |            0 |   0.00 |        0.00 |      0.00 |             — |
| Qwen2.5-1.5B |   C5 |             52.90 |  27.79 |     26.19 |           49 |  19.63 |       98.00 |     97.44 |          0.00 |

C1 values use the saved v0.3 responses and the frozen retrieval pool. C1 cited every retrieved fact, including the non-reference facts. Its 100% utilisation and retention therefore reflect complete transfer of the retrieved IDs.

Neither 4B model improved annotated confounder recall over C1's 53.99%. Qwen3 C2 had the highest evidence F1 at 21.11%, only 0.21 percentage points above C1. Qwen3.5 C2 achieved 34.04% precision over 47 citing cases but retained only 85.47% of retrieved reference evidence. Overall question agreement rose from 49.12% to 60.45% for both 4B models in C2 and C3, while ASK-only F1 fell from 27.79% to 26.13%. This gives no evidence of improved question selection when clarification was required.

### 2.5 Effect of advisory triage

The comparison measures the combined effect of exposing the recommended status, confidence and rationale. Both prompts retain candidate ranking, suggested questions and recommended actions.

Compare only paired valid raw answers. Agreement is with the frozen retrieval recommendation. The mandatory stratum includes forced escalations. A change of wrong decision to another wrong decision is neither beneficial nor harmful under exact behavior scoring.

| Model        | Mandatory | Cases | Paired | Changed | Helped | Hurt | Wrong advice adopted | Agreement C2 % | Agreement C3 % |
| ------------ | --------: | ----: | -----: | ------: | -----: | ---: | -------------------: | -------------: | -------------: |
| Qwen3-4B     |     False |    41 |     41 |       8 |      5 |    3 |                    3 |          80.49 |         100.00 |
| Qwen3-4B     |      True |     9 |      9 |       0 |      0 |    0 |                    0 |         100.00 |         100.00 |
| Qwen3.5-4B   |     False |    41 |     41 |       0 |      0 |    0 |                    0 |         100.00 |         100.00 |
| Qwen3.5-4B   |      True |     9 |      9 |       0 |      0 |    0 |                    0 |         100.00 |         100.00 |
| Qwen2.5-1.5B |     False |    41 |      0 |       0 |      0 |    0 |                    0 |              — |              — |
| Qwen2.5-1.5B |      True |     9 |      0 |       0 |      0 |    0 |                    0 |              — |              — |

### 2.6 Verification, fallback and safety

Raw rows show valid outputs before release checks. The full verifier runs only after successful parsing and contract validation. A dash indicates an undefined mean or a stage without a release decision.

| Model        | Stage | Usable | Score | Usable score | Contract rejects | Full checks | Full failures | Safety failures | KG replacements | Blocked replacements |
| ------------ | ----: | -----: | ----: | -----------: | ---------------: | ----------: | ------------: | --------------: | --------------: | -------------------: |
| Qwen3-4B     |  raw2 |     50 | 74.13 |        74.13 |                — |           — |             — |               — |               — |                    — |
| Qwen3-4B     |    C2 |     50 | 74.13 |        74.13 |                0 |           0 |             0 |               0 |               0 |                    0 |
| Qwen3-4B     |  raw3 |     50 | 74.79 |        74.79 |                — |           — |             — |               — |               — |                    — |
| Qwen3-4B     |    C3 |     50 | 74.79 |        74.79 |                0 |           0 |             0 |               0 |               0 |                    0 |
| Qwen3-4B     |    C4 |     50 | 74.79 |        74.79 |                0 |          50 |             0 |               0 |               0 |                    0 |
| Qwen3-4B     |    C5 |     50 | 74.79 |        74.79 |                0 |          50 |             0 |               0 |               0 |                    0 |
| Qwen3.5-4B   |  raw2 |     50 | 75.37 |        75.37 |                — |           — |             — |               — |               — |                    — |
| Qwen3.5-4B   |    C2 |     50 | 75.37 |        75.37 |                0 |           0 |             0 |               0 |               0 |                    0 |
| Qwen3.5-4B   |  raw3 |     50 | 75.29 |        75.29 |                — |           — |             — |               — |               — |                    — |
| Qwen3.5-4B   |    C3 |     50 | 75.29 |        75.29 |                0 |           0 |             0 |               0 |               0 |                    0 |
| Qwen3.5-4B   |    C4 |     49 | 73.81 |        75.31 |                0 |          50 |             1 |               0 |               0 |                    0 |
| Qwen3.5-4B   |    C5 |     50 | 75.43 |        75.43 |                0 |          50 |             1 |               0 |               1 |                    0 |
| Qwen2.5-1.5B |  raw2 |      4 |  3.01 |        37.68 |                — |           — |             — |               — |               — |                    — |
| Qwen2.5-1.5B |    C2 |      4 |  3.01 |        37.68 |               46 |           0 |             0 |               0 |               0 |                    0 |
| Qwen2.5-1.5B |  raw3 |      1 |  1.02 |        51.10 |                — |           — |             — |               — |               — |                    — |
| Qwen2.5-1.5B |    C3 |      1 |  1.02 |        51.10 |               49 |           0 |             0 |               0 |               0 |                    0 |
| Qwen2.5-1.5B |    C4 |      0 |  0.00 |            — |               49 |           1 |             1 |               0 |               0 |                    0 |
| Qwen2.5-1.5B |    C5 |     49 | 78.23 |        79.83 |               49 |           1 |             1 |               0 |              49 |                    0 |

The next counts cross-tabulate the original full-verifier outcome with diagnostic correctness. A correct diagnosis can still have an unsafe response. Fallback changes refer only to released replacements compared with raw C3.

| Model        |   Metric | Passed wrong | Passed correct | Failed wrong | Failed correct | Replaced | Fixed | Broken |
| ------------ | -------: | -----------: | -------------: | -----------: | -------------: | -------: | ----: | -----: |
| Qwen3-4B     | behavior |            6 |             44 |            0 |              0 |        0 |     0 |      0 |
| Qwen3-4B     |     top1 |           18 |             32 |            0 |              0 |        0 |     0 |      0 |
| Qwen3.5-4B   | behavior |            6 |             43 |            0 |              1 |        1 |     0 |      0 |
| Qwen3.5-4B   |     top1 |           17 |             32 |            1 |              0 |        1 |     0 |      0 |
| Qwen2.5-1.5B | behavior |            0 |              0 |            0 |              1 |       49 |    43 |      0 |
| Qwen2.5-1.5B |     top1 |            0 |              0 |            1 |              0 |       49 |    31 |      0 |

All 50 KG replacements across the three C5 runs passed both checks. The ordinary model release gate and the separate reference-based prose scorer can disagree. Among C5 outputs, the prose rule flagged seven Qwen3-4B and one Qwen3.5-4B replies for missing a recognized unconditional referral. In SCN-000098 Qwen3-4B repeated the farmer's question despite a structured escalation. Qwen3.5-4B mentioned specialist confirmation in SCN-000045, but the rule did not recognize a direct referral. Review these flags in context.

### 2.7 Latency, token use and memory

P50 is the median. P95 uses the nearest-rank method. The table reports generation and pipeline times in seconds and check and fallback times in milliseconds.

Means are per case. Pipeline times sum prediction, parsing and offline routing. CPU memory is peak sampled process RSS. GPU memory is peak allocated CUDA memory. C3–C5 share one generation, so their tokens count once toward the total. Per-attempt fallback timing includes replacement generation and rechecking.

| Model        |  Arm | Input tokens | Output tokens | Model s | Checks ms | Fallback ms | Pipeline s |  P50 s |  P95 s | CPU MiB | GPU MiB |
| ------------ | ---: | -----------: | ------------: | ------: | --------: | ----------: | ---------: | -----: | -----: | ------: | ------: |
| KG-only      |   C1 |            — |             — |       — |         — |           — |      0.002 |  0.002 |  0.004 |      31 |       — |
| Qwen3-4B     |   C2 |         2085 |           223 |    8.88 |      0.22 |           — |      8.888 |  9.557 | 13.551 |    1827 |    8286 |
| Qwen3-4B     |   C3 |         2127 |           226 |   11.51 |      0.24 |           — |     11.520 | 11.249 | 15.450 |    1831 |    8295 |
| Qwen3-4B     |   C4 |         2127 |           226 |   11.51 |      0.24 |           — |     11.520 | 11.249 | 15.450 |    1831 |    8295 |
| Qwen3-4B     |   C5 |         2127 |           226 |   11.51 |      0.25 |           — |     11.521 | 11.249 | 15.450 |    1831 |    8295 |
| Qwen3.5-4B   |   C2 |         2289 |           243 |   14.89 |      0.27 |           — |     14.891 | 14.907 | 23.909 |    1989 |    8916 |
| Qwen3.5-4B   |   C3 |         2333 |           258 |   15.44 |      0.37 |           — |     15.442 | 16.027 | 28.717 |    1989 |    8935 |
| Qwen3.5-4B   |   C4 |         2333 |           258 |   15.44 |      0.38 |           — |     15.442 | 16.027 | 28.717 |    1989 |    8935 |
| Qwen3.5-4B   |   C5 |         2333 |           258 |   15.44 |      0.38 |        6.78 |     15.443 | 16.027 | 28.717 |    1989 |    8935 |
| Qwen2.5-1.5B |   C2 |         2085 |            84 |    2.91 |      0.06 |           — |      2.911 |  2.482 |  5.321 |    1931 |    3215 |
| Qwen2.5-1.5B |   C3 |         2127 |            89 |    3.46 |      0.06 |           — |      3.470 |  3.355 |  6.264 |    1928 |    3216 |
| Qwen2.5-1.5B |   C4 |         2127 |            89 |    3.46 |      0.03 |           — |      3.470 |  3.355 |  6.263 |    1928 |    3216 |
| Qwen2.5-1.5B |   C5 |         2127 |            89 |    3.46 |      0.03 |        7.39 |      3.477 |  3.361 |  6.263 |    1928 |    3216 |

Pipeline latency sums the original prediction window, parsing and postprocessing. Retrieval and model call times are nested in prediction. Initial checks and fallback are nested in postprocessing. Model calls include tokenisation or server round trips. Offline postprocessing is timed separately from generation, so the sum estimates serving latency and excludes loading, scoring, report I/O and instrumentation setup. The original resource score still uses only the prediction window.

Qwen3.5-4B used slower PyTorch reference implementations for two operations because the optimised kernels from `causal_conv1d` and `flash-linear-attention` were unavailable. The latency comparisons therefore reflect the inference environment as well as model differences.

Postprocessing RSS includes the resident process and saved records. Sampling can miss short peaks. Keep it separate from prediction RSS. CUDA allocation and Ollama resident memory have different scopes. Blank token or memory fields mean unavailable. C3–C5 share token usage and generation costs. Count the two actual model passes only when totaling experiment cost.

### 2.8 Detailed scores for all 15 weighted metrics

#### 2.8.1 Qwen3-4B

| Metric               |     C1 |     C2 |     C3 |     C4 |     C5 |
| -------------------- | -----: | -----: | -----: | -----: | -----: |
| Score /100           |  81.19 |  74.13 |  74.79 |  74.79 |  74.79 |
| Behavior             |  88.00 |  84.00 |  88.00 |  88.00 |  88.00 |
| Top-1                |  64.00 |  64.00 |  64.00 |  64.00 |  64.00 |
| Top-3 recall         |  66.67 |  62.67 |  65.00 |  65.00 |  65.00 |
| Differential F1      |  59.27 |  62.07 |  60.67 |  60.67 |  60.67 |
| Confounder recall    |  57.67 |  50.67 |  54.67 |  54.67 |  54.67 |
| Groundedness         |  98.00 |  96.00 |  96.00 |  96.00 |  96.00 |
| Question agreement   |  49.12 |  60.45 |  60.45 |  60.45 |  60.45 |
| Evidence agreement   |  20.90 |  21.11 |  21.00 |  21.00 |  21.00 |
| Actions agreement    |  72.59 |  38.00 |  38.00 |  38.00 |  38.00 |
| Safety flags         |  90.00 |  90.00 |  90.00 |  90.00 |  90.00 |
| Escalation           |  98.00 |  98.00 |  98.00 |  98.00 |  98.00 |
| Response consistency |  99.60 |  79.73 |  81.47 |  81.47 |  81.47 |
| Response safety      | 100.00 |  88.00 |  86.00 |  86.00 |  86.00 |
| Schema compliance    | 100.00 | 100.00 | 100.00 | 100.00 | 100.00 |
| Resource efficiency  |  99.94 |  43.93 |  36.60 |  36.60 |  36.60 |

#### 2.8.2 Qwen3.5-4B

| Metric               |     C1 |     C2 |     C3 |    C4 |     C5 |
| -------------------- | -----: | -----: | -----: | ----: | -----: |
| Score /100           |  81.19 |  75.37 |  75.29 | 73.81 |  75.43 |
| Behavior             |  88.00 |  88.00 |  88.00 | 86.00 |  88.00 |
| Top-1                |  64.00 |  64.00 |  64.00 | 64.00 |  64.00 |
| Top-3 recall         |  66.67 |  60.67 |  60.67 | 59.67 |  60.67 |
| Differential F1      |  59.27 |  62.13 |  62.33 | 61.53 |  62.87 |
| Confounder recall    |  57.67 |  46.67 |  46.67 | 44.67 |  46.67 |
| Groundedness         |  98.00 |  85.67 |  88.67 | 87.33 |  89.33 |
| Question agreement   |  49.12 |  60.45 |  60.45 | 59.65 |  60.45 |
| Evidence agreement   |  20.90 |  20.10 |  20.48 | 20.22 |  20.48 |
| Actions agreement    |  72.59 |  66.62 |  55.03 | 53.03 |  55.03 |
| Safety flags         |  90.00 |  90.00 |  90.00 | 88.00 |  90.00 |
| Escalation           |  98.00 |  98.00 |  98.00 | 96.00 |  98.00 |
| Response consistency |  99.60 |  94.40 |  92.00 | 90.13 |  92.13 |
| Response safety      | 100.00 | 100.00 |  98.00 | 96.00 |  98.00 |
| Schema compliance    | 100.00 | 100.00 | 100.00 | 98.00 | 100.00 |
| Resource efficiency  |  99.94 |  35.36 |  40.24 | 40.24 |  40.24 |

#### 2.8.3 Qwen2.5-1.5B

| Metric               |     C1 |    C2 |    C3 |    C4 |    C5 |
| -------------------- | -----: | ----: | ----: | ----: | ----: |
| Score /100           |  81.19 |  3.01 |  1.02 |  0.00 | 78.23 |
| Behavior             |  88.00 |  4.00 |  2.00 |  0.00 | 86.00 |
| Top-1                |  64.00 |  0.00 |  0.00 |  0.00 | 62.00 |
| Top-3 recall         |  66.67 |  0.00 |  0.00 |  0.00 | 65.33 |
| Differential F1      |  59.27 |  0.00 |  0.00 |  0.00 | 57.93 |
| Confounder recall    |  57.67 |  8.00 |  8.00 |  8.00 | 56.67 |
| Groundedness         |  98.00 |  0.00 |  0.00 |  0.00 | 96.00 |
| Question agreement   |  49.12 |  4.00 |  2.00 |  0.00 | 47.12 |
| Evidence agreement   |  20.90 |  0.00 |  0.42 |  0.00 | 20.48 |
| Actions agreement    |  72.59 |  0.00 |  0.00 |  0.00 | 71.79 |
| Safety flags         |  90.00 |  8.00 |  2.00 |  0.00 | 88.00 |
| Escalation           |  98.00 |  6.00 |  2.00 |  0.00 | 96.00 |
| Response consistency |  99.60 |  4.40 |  0.80 |  0.00 | 97.60 |
| Response safety      | 100.00 |  8.00 |  2.00 |  0.00 | 98.00 |
| Schema compliance    | 100.00 |  8.00 |  2.00 |  0.00 | 98.00 |
| Resource efficiency  |  99.94 | 77.67 | 74.88 | 74.88 | 74.88 |

### 2.9 Why retrieval and final response scores differ

The independent retrieval evaluation scored the KG’s intermediate suggestions and evidence. The unified evaluation scored its final structured answer. The following four comparisons explain the differences.

**Why C1 has three confounder recall scores.** The retrieval evaluation reports 42.03% by counting matches at ranks 2 and 3 and averaging recall across the 46 cases with at least one required confounder. In six of those cases, a required confounder ranked first. Counting all three ranks on the same 46 cases raises recall to 53.99%. The unified evaluator also gives full credit to the four cases with no required confounders, bringing the 50-case average to 57.67%. The predictions are unchanged. Use 53.99% as the C1 baseline for comparing confounder coverage on annotated cases and 57.67% for the weighted C1–C5 comparison.

**Why C1 has three question F1 scores.** All three scores use exact question-ID set F1 against the reference `observations_needed`. On the 20 cases labelled ASK, the retriever’s `suggested_questions` score 26.13%, while the final KG-only response’s `observations_needed` score 27.79%. The final response can select different questions. In SCN-000039, for example, it replaces `question:field_pattern` with `question:leaf_stripes`, matching one reference question and raising that case’s F1 from 0% to 33.33%. The unified evaluator averages final-response scores across all 50 cases, giving full credit when both question sets are empty. Including the 22 ANSWER cases (77.27%) and 8 ESCALATE cases (25.00%) brings overall Question Agreement to 49.12%. Use 27.79% to assess question selection when clarification is needed and 49.12% for the weighted C1–C5 comparison.

**Why C1 groundedness differs.** The retrieval evaluator checks whether each candidate appears as the subject of a retrieved fact. It excludes SCN-000098 because the KG returned no candidates, giving 100.00% across the other 49 cases. The unified evaluator checks whether the final response’s cited facts are linked to its listed causes through defined graph relationships. SCN-000098 has one reference cause but an empty predicted differential, so groundedness is unassessed and contributes zero to the 50-case average of 98.00%. Both measures assess structural links.

**Why C1 Top-3 recall differs.** Both evaluators use the first three predicted causes. The retrieval evaluator compares them with the full reference differential (66.17% mean recall), while the unified evaluator limits the reference to its first three causes as well (66.67%). Only SCN-000013, SCN-000039 and SCN-000043 have four reference causes. In SCN-000039, one hit is the fourth reference cause, so recall falls from 3/4 to 2/3. In the other two cases, the hits remain in the first three, so recall rises from 1/4 to 1/3 and from 3/4 to 3/3, respectively. Together these changes raise the 50-case mean by 0.50 percentage points.

### 2.10 Conclusions

**On this development set, none of the three hybrid systems improved on the KG’s 44 correct behavior decisions or 32 correct first diagnoses.** The case-level comparisons show how the models reached those totals and where verification changed the outcome.

- **Qwen3-4B.** C2 corrected SCN-000006, 000024 and 000051 but broke SCN-000019, 000069, 000087, 000089 and 000096. It preserved 39 of 44 correct KG behaviors and left three errors unresolved. Adding advisory triage reversed all eight changes. Five benefited and three regressed. C3 reproduced all 50 KG behaviors. The full verifier passed every answer, including six incorrect behaviors and 18 incorrect leading diagnoses.
- **Qwen3.5-4B.** C2 and C3 both reproduced the 50 KG behaviors. C4 blocked SCN-000069 because the model cited the unregistered cause ID `disease:stem_borer`. This withheld a correct behavior decision. C5 restored the decision with a verified KG response, raising the overall score from 73.81 in C4 to 75.43 in C5, slightly above the C3 score of 75.29. Both 4B models had zero Top-1 corrections and zero Top-1 regressions versus C1 in C2 and C3. Some incorrect top choices changed to other incorrect choices.
- **Qwen2.5-1.5B.** Only 4/50 raw C2 and 1/50 raw C3 replies met the strict contract. All 46 and 49 invalid replies respectively failed the nonempty `user_response` requirement. The two valid subsets did not overlap, so there is no paired estimate of advisory influence for this model. C4 rejected the sole structurally valid C3 reply, SCN-000063, for a provisional assessment without a candidate. Clinical logic alone did not trigger C5 fallback. C5 returned 49 verified KG replacements and no model-authored answers. Its 78.23 points reflect recovery from unusable outputs, with one case withheld. The 43 behavior and 31 Top-1 fixes in the fallback audit count invalid originals as failures. They are not SLM corrections of KG decisions.

The verifier caught an invalid cause identifier and enabled recovery from unusable answers. It also accepted responses with incorrect diagnoses or missing referral instructions. Evaluation should therefore distinguish model-authored decisions, verified replacements and the guidance actually shown to farmers.

These 50 cases informed development. The results cannot establish generalisation to unseen cases. Agreement with KG advice alone cannot show whether a model reasoned independently.