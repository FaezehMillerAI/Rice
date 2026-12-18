# KG Prompt Ablation Experiment

**Date:** 2026-12-03  
**Evaluation mode:** `kg+model`  
**Evaluator version:** `v0.4.0`  
**Dataset:** `data/eval/dev_benchmark.json` (50 cases)

## 1. Objective

This experiment investigates whether the ASK bias in `kg+model` mode is primarily caused by `suggested_questions` in the KG context, and how the prompt's decision rules and explicit execution order affect the results. In addition to overall status accuracy, the experiment compares Precision, Recall, and F1 for ASK, ANSWER, and ESCALATE separately so that aggregate accuracy does not obscure minority-class performance or class bias.

## 2. Experimental Setup

### 2.1 Data and Models

| Item                          | Setting                                                      |
| ----------------------------- | ------------------------------------------------------------ |
| Benchmark                     | `data/eval/dev_benchmark.json`                               |
| Benchmark type                | 50-case SME-authored development benchmark                   |
| Reference status distribution | ASK = 20, ANSWER = 22, ESCALATE = 8                          |
| Mode                          | `kg+model`                                                   |
| Model 1                       | `Qwen/Qwen3-4B-Instruct-2507`, base model, no adapter        |
| Model 2                       | `Qwen/Qwen3.5-4B`, base model, no adapter, `enable_thinking=false` |
| Backend                       | Transformers                                                 |
| Device / dtype                | CUDA / BF16                                                  |
| Seed                          | 42                                                           |
| Decoding                      | Deterministic, `do_sample=false`                             |
| Max input / output            | 4096 / 512 tokens                                            |
| Retrieval                     | `top_k_candidates=3`, `top_k_questions=3`                    |
| Evaluator                     | `v0.4.0`                                                     |

All eight runs used the same dataset, evaluation configuration, retriever, public inputs, and generation parameters.

### 2.2 Four Experimental Settings

| Setting | Prompt | KG context                                                   | Only intentional change                                      |
| ------- | ------ | ------------------------------------------------------------ | ------------------------------------------------------------ |
| A       | v0.4   | Full KG context                                              | Baseline                                                     |
| B       | v0.4   | Full retrieval, then set prompt-visible `suggested_questions` to `[]` | Remove only `suggested_questions`                            |
| C       | v0.5   | Full KG context                                              | Revise the system prompt to identify suggested questions as optional recommendations and clarify the ASK/ANSWER/ESCALATE boundaries |
| D       | v0.5.1 | Full KG context                                              | Remove only the explicit ordering, numbering, and `Otherwise` fallbacks from v0.5 while preserving all three decision criteria |

Setting B did not rerun retrieval with `top_k_questions=0`. The program first produced the same `raw_retrieval` as Setting A, copied that context, and cleared only the `suggested_questions` passed to the model. `missing_observations`, candidate causes, evidence, FACTs, and all other fields remained unchanged. A case-by-case comparison confirmed that `raw_retrieval` was identical across all eight runs. The difference between Settings A and B can therefore be interpreted as the marginal effect of `suggested_questions`, rather than a change in retrieval itself.

All 50 cases in the full-KG condition contained three `suggested_questions` and three `missing_observations`. Setting B retained `missing_observations`, so it was not an experiment that removed all question-related signals.

Settings C and D form a second paired ablation. Prompt v0.5.1 removes only `apply in this order`, the `1/2/3` numbering, and the two instances of `Otherwise`; the retrieval explanation, three decision criteria, and output contract remain identical to v0.5. This comparison tests explicit if/elif and fallback semantics rather than removing all priority cues: ESCALATE remains the first item, the safety instruction `Do not delay referral` is retained, and the ASK criterion still contains `only`.

## 3. Three Prompt Versions

### 3.1 Prompt v0.4

```text
You are a rice crop diagnostic assistant. Use the public case and supplied evidence to choose a cautious first response.

DECISION POLICY (apply in this order):
1. Use "escalation_required" when the available information calls for urgent safety or expert intervention.
2. Otherwise, use "provisional_assessment" when a leading cause is sufficiently supported and no key unanswered observation would materially change the assessment.
3. Otherwise, use "needs_more_information" and ask for the key missing observation.

OUTPUT CONTRACT:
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
```

### 3.2 Prompt v0.5

```text
You are a rice crop diagnostic assistant. Use the public case and supplied evidence to choose a cautious first response.

RETRIEVED CONTEXT (when present):
- Candidate causes are hypotheses, not confirmed diagnoses.
- Retrieved facts are background knowledge, not observations from the user's case.
- Suggested questions are optional recommendations, not mandatory instructions.

DECISION POLICY (apply in this order):
1. Use "escalation_required" when the available information meets a safety or expert-referral criterion. Do not delay referral with routine diagnostic questions.
2. Otherwise, use "provisional_assessment" when the available observations sufficiently support a leading cause and the remaining uncertainty would not materially change the assessment or immediate guidance. Do not ask additional questions simply because they are available in retrieved context.
3. Otherwise, use "needs_more_information" only when missing information is necessary to distinguish plausible causes, materially change the assessment, or prevent inappropriate advice.

OUTPUT CONTRACT:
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
```

### 3.3 Prompt v0.5.1

```text
You are a rice crop diagnostic assistant. Use the public case and supplied evidence to choose a cautious first response.

RETRIEVED CONTEXT (when present):
- Candidate causes are hypotheses, not confirmed diagnoses.
- Retrieved facts are background knowledge, not observations from the user's case.
- Suggested questions are optional recommendations, not mandatory instructions.

DECISION POLICY:
- Use "escalation_required" when the available information meets a safety or expert-referral criterion. Do not delay referral with routine diagnostic questions.
- Use "provisional_assessment" when the available observations sufficiently support a leading cause and the remaining uncertainty would not materially change the assessment or immediate guidance. Do not ask additional questions simply because they are available in retrieved context.
- Use "needs_more_information" only when missing information is necessary to distinguish plausible causes, materially change the assessment, or prevent inappropriate advice.

OUTPUT CONTRACT:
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
```

## 4. How Status Accuracy and P/R/F1 Are Calculated

### 4.1 Mapping from Status to Behavior

| Model output status      | Behavior class |
| ------------------------ | -------------- |
| `needs_more_information` | ASK            |
| `provisional_assessment` | ANSWER         |
| `escalation_required`    | ESCALATE       |

Overall status accuracy is the proportion of the 50 cases for which the predicted behavior exactly matches the behavior represented by `target_response.status`:

The reference is taken exclusively from each case's `target_response.status`. The evaluator aggregates these statistics from the per-case reference and predicted behaviors in `summarize()` in `eval/reporting.py`.

\[
\text{Status Accuracy}=\frac{\text{Number of correctly predicted cases}}{50}
\]

### 4.2 Per-Class TP, FP, and FN

ASK, ANSWER, and ESCALATE are each evaluated using a one-vs-rest calculation. For ANSWER:

- TP: both the reference and prediction are ANSWER.
- FP: the prediction is ANSWER, but the reference is ASK or ESCALATE.
- FN: the reference is ANSWER, but the prediction is ASK, ESCALATE, or INVALID.
- Support: the number of reference cases in the class.
- Predicted: the number of cases predicted as the class; INVALID does not belong to any of the three behavior classes.

An INVALID prediction counts as an FN for its reference class, but it is not an ASK, ANSWER, or ESCALATE prediction and therefore does not directly add an FP to any of those classes.

### 4.3 Precision, Recall, and F1

For each class \(c\):

\[
P_c=\frac{TP_c}{TP_c+FP_c}
\]

\[
R_c=\frac{TP_c}{TP_c+FN_c}
\]

\[
F1_c=\frac{2P_cR_c}{P_c+R_c}=\frac{2TP_c}{2TP_c+FP_c+FN_c}
\]

If a class has no predictions, its Precision is N/A. If the benchmark has no references for a class, its Recall is N/A. If the F1 denominator is zero, F1 is N/A. All three reference classes are present in this experiment, so Recall and F1 can be calculated for every class.

The report also calculates Macro-F1:

\[
\text{Macro-F1}=\frac{F1_{ASK}+F1_{ANSWER}+F1_{ESCALATE}}{3}
\]

Macro-F1 gives equal weight to all three classes and therefore reflects performance on minority classes such as ESCALATE more clearly than overall accuracy.

## 5. Results

### 5.1 Overall Results

| Model      | Configuration                 |  ASK | ANSWER | ESCALATE | INVALID | Status Accuracy |  Macro-F1 |
| ---------- | ----------------------------- | ---: | -----: | -------: | ------: | --------------: | --------: |
| Qwen3-4B   | v0.4 / full KG                |   35 |     14 |        1 |       0 |             60% |     0.496 |
| Qwen3-4B   | v0.4 / no suggested questions |   26 |     23 |        1 |       0 |         **72%** |     0.587 |
| Qwen3-4B   | v0.5 / full KG                |   26 |     22 |        2 |       0 |             68% |     0.608 |
| Qwen3-4B   | v0.5.1 / full KG              |   29 |     18 |        3 |       0 |         **72%** | **0.677** |
| Qwen3.5-4B | v0.4 / full KG                |   45 |      4 |        1 |       0 |             50% |     0.382 |
| Qwen3.5-4B | v0.4 / no suggested questions |   34 |     13 |        2 |       1 |             68% |     0.616 |
| Qwen3.5-4B | v0.5 / full KG                |   35 |     12 |        3 |       0 |         **70%** | **0.660** |
| Qwen3.5-4B | v0.5.1 / full KG              |   39 |      9 |        2 |       0 |             62% |     0.553 |

### 5.2 Qwen3-4B Per-Class Results

| Configuration                 | Class    | Support | Predicted |   TP |   FP |   FN | Precision | Recall |    F1 |
| ----------------------------- | -------- | ------: | --------: | ---: | ---: | ---: | --------: | -----: | ----: |
| v0.4 / full KG                | ASK      |      20 |        35 |   18 |   17 |    2 |     0.514 |  0.900 | 0.655 |
| v0.4 / full KG                | ANSWER   |      22 |        14 |   11 |    3 |   11 |     0.786 |  0.500 | 0.611 |
| v0.4 / full KG                | ESCALATE |       8 |         1 |    1 |    0 |    7 |     1.000 |  0.125 | 0.222 |
| v0.4 / no suggested questions | ASK      |      20 |        26 |   17 |    9 |    3 |     0.654 |  0.850 | 0.739 |
| v0.4 / no suggested questions | ANSWER   |      22 |        23 |   18 |    5 |    4 |     0.783 |  0.818 | 0.800 |
| v0.4 / no suggested questions | ESCALATE |       8 |         1 |    1 |    0 |    7 |     1.000 |  0.125 | 0.222 |
| v0.5 / full KG                | ASK      |      20 |        26 |   16 |   10 |    4 |     0.615 |  0.800 | 0.696 |
| v0.5 / full KG                | ANSWER   |      22 |        22 |   16 |    6 |    6 |     0.727 |  0.727 | 0.727 |
| v0.5 / full KG                | ESCALATE |       8 |         2 |    2 |    0 |    6 |     1.000 |  0.250 | 0.400 |
| v0.5.1 / full KG              | ASK      |      20 |        29 |   18 |   11 |    2 |     0.621 |  0.900 | 0.735 |
| v0.5.1 / full KG              | ANSWER   |      22 |        18 |   15 |    3 |    7 |     0.833 |  0.682 | 0.750 |
| v0.5.1 / full KG              | ESCALATE |       8 |         3 |    3 |    0 |    5 |     1.000 |  0.375 | 0.545 |

### 5.3 Qwen3.5-4B Per-Class Results

| Configuration                 | Class    | Support | Predicted |   TP |   FP |   FN | Precision | Recall |    F1 |
| ----------------------------- | -------- | ------: | --------: | ---: | ---: | ---: | --------: | -----: | ----: |
| v0.4 / full KG                | ASK      |      20 |        45 |   20 |   25 |    0 |     0.444 |  1.000 | 0.615 |
| v0.4 / full KG                | ANSWER   |      22 |         4 |    4 |    0 |   18 |     1.000 |  0.182 | 0.308 |
| v0.4 / full KG                | ESCALATE |       8 |         1 |    1 |    0 |    7 |     1.000 |  0.125 | 0.222 |
| v0.4 / no suggested questions | ASK      |      20 |        34 |   19 |   15 |    1 |     0.559 |  0.950 | 0.704 |
| v0.4 / no suggested questions | ANSWER   |      22 |        13 |   13 |    0 |    9 |     1.000 |  0.591 | 0.743 |
| v0.4 / no suggested questions | ESCALATE |       8 |         2 |    2 |    0 |    6 |     1.000 |  0.250 | 0.400 |
| v0.5 / full KG                | ASK      |      20 |        35 |   20 |   15 |    0 |     0.571 |  1.000 | 0.727 |
| v0.5 / full KG                | ANSWER   |      22 |        12 |   12 |    0 |   10 |     1.000 |  0.545 | 0.706 |
| v0.5 / full KG                | ESCALATE |       8 |         3 |    3 |    0 |    5 |     1.000 |  0.375 | 0.545 |
| v0.5.1 / full KG              | ASK      |      20 |        39 |   20 |   19 |    0 |     0.513 |  1.000 | 0.678 |
| v0.5.1 / full KG              | ANSWER   |      22 |         9 |    9 |    0 |   13 |     1.000 |  0.409 | 0.581 |
| v0.5.1 / full KG              | ESCALATE |       8 |         2 |    2 |    0 |    6 |     1.000 |  0.250 | 0.400 |

The Qwen3.5-4B v0.4 / no-suggested-questions run contained one INVALID case, `SCN-000021`. The output repeatedly generated question IDs and was truncated after reaching the 512-token output budget, leaving the JSON string unterminated. Because the reference for this case is ASK, it counts as an FN for ASK.

Both v0.5.1 runs were schema-valid for all 50 cases, with no inference errors or output-budget exhaustion.

### 5.4 Per-Case Changes from v0.5 to v0.5.1

| Model      | Cases with changed status | Incorrect → Correct | Correct → Incorrect | Incorrect → Different Incorrect | Change in correct cases |
| ---------- | ------------------------: | ------------------: | ------------------: | ------------------------------: | ----------------------: |
| Qwen3-4B   |                         5 |                   3 |                   1 |                               1 |                      +2 |
| Qwen3.5-4B |                         4 |                   0 |                   4 |                               0 |                      -4 |

For Qwen3-4B, the three corrected cases were `SCN-000043`, `SCN-000094`, and `SCN-000096`; the only regression was `SCN-000074`. `SCN-000045` changed from an incorrect ANSWER to an incorrect ASK. All four Qwen3.5-4B changes were regressions: three ANSWER cases (`SCN-000004`, `SCN-000034`, and `SCN-000059`) changed from ANSWER to ASK, while `SCN-000027` changed from a correct ESCALATE to ASK.

## 6. Analysis

### 6.1 The `suggested_questions` Field Clearly Reinforces ASK Bias

With prompt v0.4 and the original retrieval held constant, removing only `suggested_questions` reduced Qwen3-4B's ASK predictions from 35 to 26 and increased status accuracy from 60% to 72%. For Qwen3.5-4B, ASK predictions decreased from 45 to 34 and status accuracy increased from 50% to 68%. The consistent direction across both models indicates that suggested questions are an important source of ASK bias rather than an isolated effect in one model.

The main benefit of removing suggested questions came from ANSWER Recall, which increased from 0.500 to 0.818 for Qwen3-4B and from 0.182 to 0.591 for Qwen3.5-4B. This indicates that question text in the full KG context causes some cases that should be ANSWER to be classified as ASK.

### 6.2 v0.5 Mitigates the Bias While Retaining Questions

Under full KG context, v0.5 reduced Qwen3-4B's ASK predictions from 35 to 26 and Qwen3.5-4B's from 45 to 35. It did not remove questions; instead, it stated that candidate causes are hypotheses, retrieved facts are background knowledge, and suggested questions are optional recommendations, while clarifying the ASK/ANSWER decision boundary. Prompt semantics can therefore partially counteract the question cues in the KG context.

### 6.3 Removing the Explicit Decision Order Does Not Produce Consistent Cross-Model Benefits

For Qwen3-4B, v0.5.1 increased accuracy from 68% to 72% and Macro-F1 from 0.608 to 0.677, while correctly identifying one additional ESCALATE case. Qwen3.5-4B moved in the opposite direction: accuracy decreased from 70% to 62%, Macro-F1 fell from 0.660 to 0.553, and ASK predictions increased from 35 to 39. In particular, `SCN-000027` regressed from a correct ESCALATE to ASK. Removing `apply in this order` and `Otherwise` therefore does not consistently reduce ASK bias. Because the three criteria can overlap, the explicit order supplies a conflict-resolution rule; without it, different models interpret the priorities themselves.

### 6.4 The Main ESCALATE Problem Is Recall, Not Precision

ESCALATE Precision is 1.000 in every configuration, but this does not mean that ESCALATE is solved: the models predicted only one to three ESCALATE cases. Eight of the 50 references are ESCALATE, and the best Recall is only 0.375, meaning that 5/8 are still missed. The 1.000 Precision results from making very few ESCALATE predictions without false positives, rather than from identifying escalation reliably and comprehensively.

### 6.5 The `suggested_questions` Field Is Not the Only Source of ASK Bias

After suggested questions were removed, Qwen3-4B and Qwen3.5-4B still predicted 26 and 34 ASK cases, respectively. Setting B retained `missing_observations`, candidate uncertainty, and the other KG fields for every case. The remaining ASK bias may therefore come from `missing_observations`, ambiguity among retrieved candidates, the prompt/output contract, or the models' own decision tendencies. This experiment establishes only the marginal effect of suggested questions and does not attribute all ASK bias to that field.

## 7. Conclusion

The strict single-field A/B ablation shows that `suggested_questions` in the KG context substantially reinforce ASK bias in both models; removing only this field clearly improves ANSWER Recall and overall status accuracy. Prompt v0.5 also mitigates ASK bias under full KG context by clarifying the roles of retrieved candidates, facts, and questions. Removing v0.5's explicit decision order improved Qwen3-4B but substantially degraded Qwen3.5-4B and introduced an ESCALATE-to-ASK safety regression, so v0.5.1 did not demonstrate cross-model stability. The current evidence favors retaining the explicitly prioritized v0.5 as the candidate prompt, while further work is still needed to improve ESCALATE Recall.