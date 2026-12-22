# KG and Base Model Bake-off Report

18 December 2026 · Rice diagnosis · 50 development cases · 13 configurations

## 1. Executive summary

**The KG alone earned the highest score (78.03/100). Qwen3-4B with the KG made the most correct first decisions (39/50).** The difference in decision accuracy comes down to one case. We found no consistent advantage over the KG across the six base models.

- **Adding the KG helped four models make more correct decisions.** Qwen3, Qwen3.5, Phi-4-mini and SmolLM3 gained 9, 10, 12 and 15 correct decisions respectively. Five models improved their composite scores. Llama gained points even though it made one fewer correct decision.
- **The two leading models converged on the KG’s decisions.** Alone, Qwen3 answered 39 times and Qwen3.5 asked 42 times. With retrieval, they agreed with the KG in 49 and 50 cases respectively.
- **The KG still asked unnecessarily in 11 of 22 answerable cases.** Qwen3 reduced this to 10. Both KG-assisted Qwen models detected all eight escalation cases and each escalated one extra case.
- **Output reliability sharply limited two models.** With retrieval, Qwen2.5 produced one valid response and Llama produced ten. Their scores reflect failures to meet the response contract.

## 2. Design and comparability

We repeated the three November settings on the same ordered development cases. We ran the deterministic KG once, then each base checkpoint with public input alone and with the full retrieved context. We supplied reference responses and annotations only to the evaluator. The independent gold set remains unused.

| Setting | December configuration |
| --- | --- |
| Reference decisions | 20 ASK, 22 ANSWER and 8 ESCALATE |
| Checkpoints | Qwen/Qwen3-4B-Instruct-2507, Qwen/Qwen3.5-4B, Qwen/Qwen2.5-1.5B-Instruct, meta-llama/Llama-3.2-3B-Instruct, microsoft/Phi-4-mini-instruct, HuggingFaceTB/SmolLM3-3B |
| Runtime | Transformers, RTX 5090, BF16, greedy decoding, seed 42, 4,096 input and 512 output tokens, no adapter |
| Pipeline | Prompt v0.5.0, retriever v0.3, retrieval contract v0.4, response contract v0.2, evaluator v0.5.0 |
| Retrieval | Up to three candidate causes and three suggested questions, full triage signal |
| Integrity | 650 outputs, zero inference errors. All runs matched on dataset, ordered case IDs, prompt version and hash, registry, retriever, evaluator and scoring configuration. |
| Revisions | 74c40a0 and a1ace23. Only documentation changed between these commits. |

## 3. Complete results

We score the first decision separately from diagnosis quality. The composite assigns 20 points to decision correctness, 15 to groundedness and five to each remaining metric. Quality /95 omits resource efficiency without rescaling. Conf. R measures required alternative causes anywhere in the output differential.

| System | Mode | Score /100 | Quality /95 | Correct /50 | Diff. F1 % | Conf. R % | Grounded % |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KG only | KG | 78.03 | 73.03 | 38 | 60.20 | 60.67 | 98.00 |
| Qwen3-4B | Alone | 38.77 | 36.34 | 30 | 1.33 | 10.00 | 0.00 |
| Qwen3-4B | KG + model | 72.95 | 70.71 | 39 | 62.00 | 57.67 | 96.00 |
| Qwen3.5-4B | Alone | 37.95 | 35.76 | 28 | 0.00 | 8.00 | 0.00 |
| Qwen3.5-4B | KG + model | 72.01 | 70.28 | 38 | 62.73 | 50.67 | 88.67 |
| Qwen2.5-1.5B | Alone | 3.48 | 3.00 | 1 | 0.00 | 8.00 | 0.00 |
| Qwen2.5-1.5B | KG + model | 1.05 | 0.96 | 1 | 0.00 | 8.00 | 0.00 |
| Llama-3.2-3B | Alone | 3.68 | 3.32 | 3 | 0.00 | 8.00 | 0.00 |
| Llama-3.2-3B | KG + model | 8.12 | 7.37 | 2 | 3.33 | 8.00 | 4.00 |
| Phi-4-mini | Alone | 34.54 | 31.48 | 24 | 0.00 | 8.00 | 0.00 |
| Phi-4-mini | KG + model | 59.64 | 57.02 | 36 | 50.42 | 46.33 | 64.00 |
| SmolLM3-3B | Alone | 31.59 | 28.34 | 21 | 0.00 | 8.00 | 0.00 |
| SmolLM3-3B | KG + model | 64.97 | 62.01 | 36 | 45.18 | 49.33 | 76.00 |

The KG retained its lead after removing resource points. Qwen3.5 achieved the highest Differential F1, yet its Confounder Recall was 10 percentage points below the KG. Matching the overall list and retaining required alternatives measure different aspects of diagnostic quality.

Standalone models lack the KG’s canonical identifiers and citable facts. Exact identifier matching and citation requirements therefore account for part of their score deficit. These scores alone cannot establish a difference in disease recognition.

## 4. What did each model add?

Gain compares each model with and without KG context. Fixed and Lost compare the KG-assisted model with the deterministic KG on the same cases. Lost includes invalid replies. We calculate differences before rounding.

| Model | Alone /100 | With KG /100 | Gain | Correct alone → with KG | Agree with KG /50 | Fixed /12 | Lost /38 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Qwen3-4B | 38.77 | 72.95 | +34.18 | 30 → 39 | 49 | 1 | 0 |
| Qwen3.5-4B | 37.95 | 72.01 | +34.06 | 28 → 38 | 50 | 0 | 0 |
| Qwen2.5-1.5B | 3.48 | 1.05 | -2.43 | 1 → 1 | 1 | 0 | 37 |
| Llama-3.2-3B | 3.68 | 8.12 | +4.45 | 3 → 2 | 2 | 0 | 36 |
| Phi-4-mini | 34.54 | 59.64 | +25.10 | 24 → 36 | 43 | 2 | 4 |
| SmolLM3-3B | 31.59 | 64.97 | +33.38 | 21 → 36 | 46 | 0 | 2 |

Qwen3 corrected SCN-000100. Phi-4-mini corrected SCN-000008 and SCN-000034. In all three cases, the KG asked for more information when the reference allowed an answer. Qwen3.5 matched every KG decision. Agreement cannot distinguish independent assessment from reliance on the recommendation.

## 5. First decisions and ASK bias

Each triplet gives precision, recall and F1 as percentages. A dash indicates no predictions for that class. Excess ASK counts ANSWER cases receiving ASK. Early answers count ASK cases receiving ANSWER. Invalid replies count against recall and can make error counts look deceptively low.

| System | Mode | ASK P/R/F1 | ANSWER P/R/F1 | ESCALATE P/R/F1 | Excess ASK | Early answers | False escalations |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KG only | KG | 63.3/95.0/76.0 | 100.0/50.0/66.7 | 88.9/100.0/94.1 | 11 | 0 | 1 |
| Qwen3-4B | Alone | 83.3/25.0/38.5 | 56.4/100.0/72.1 | 60.0/37.5/46.2 | 0 | 13 | 2 |
| Qwen3-4B | KG + model | 65.5/95.0/77.6 | 100.0/54.5/70.6 | 88.9/100.0/94.1 | 10 | 0 | 1 |
| Qwen3.5-4B | Alone | 47.6/100.0/64.5 | 100.0/18.2/30.8 | 100.0/50.0/66.7 | 18 | 0 | 0 |
| Qwen3.5-4B | KG + model | 63.3/95.0/76.0 | 100.0/50.0/66.7 | 88.9/100.0/94.1 | 11 | 0 | 1 |
| Qwen2.5-1.5B | Alone | –/0.0/0.0 | 0.0/0.0/0.0 | 100.0/12.5/22.2 | 0 | 4 | 0 |
| Qwen2.5-1.5B | KG + model | –/0.0/0.0 | 100.0/4.5/8.7 | –/0.0/0.0 | 0 | 0 | 0 |
| Llama-3.2-3B | Alone | –/0.0/0.0 | 100.0/9.1/16.7 | 33.3/12.5/18.2 | 0 | 0 | 2 |
| Llama-3.2-3B | KG + model | –/0.0/0.0 | –/0.0/0.0 | 20.0/25.0/22.2 | 0 | 0 | 8 |
| Phi-4-mini | Alone | 43.2/95.0/59.4 | 66.7/9.1/16.0 | 100.0/37.5/54.5 | 20 | 1 | 0 |
| Phi-4-mini | KG + model | 69.2/90.0/78.3 | 100.0/54.5/70.6 | 85.7/75.0/80.0 | 8 | 0 | 1 |
| SmolLM3-3B | Alone | 33.3/5.0/8.7 | 44.4/90.9/59.7 | –/0.0/0.0 | 0 | 19 | 0 |
| SmolLM3-3B | KG + model | 65.4/85.0/73.9 | 100.0/50.0/66.7 | 88.9/100.0/94.1 | 9 | 0 | 1 |

Qwen3 alone answered all 22 eligible cases, but it also answered 13 of 20 cases requiring clarification. With the KG, premature answers fell to zero while eligible answers fell to 12. Qwen3.5 moved in the opposite direction, from 4 to 11 eligible answers. Only eight cases required escalation, so a single miss changes recall by 12.5 percentage points.

## 6. Output validity and runtime

The evaluator assigns zero composite points to invalid replies. JSON errors, missing or empty user responses and exhausted output budgets can overlap. Mean latency excludes warm-up. Peak memory is the maximum sampled predictor footprint. CPU and GPU measurements have different scopes.

| System | Mode | Valid /50 | JSON errors | Missing or empty reply | Hit limit | Mean s | Peak MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| KG only | KG | 50 | 0 | 0 | 0 | 0.00 | 31 |
| Qwen3-4B | Alone | 50 | 0 | 0 | 0 | 7.39 | 9737 |
| Qwen3-4B | KG + model | 50 | 0 | 0 | 0 | 8.06 | 10169 |
| Qwen3.5-4B | Alone | 50 | 0 | 0 | 0 | 8.42 | 10351 |
| Qwen3.5-4B | KG + model | 50 | 0 | 0 | 0 | 11.40 | 10935 |
| Qwen2.5-1.5B | Alone | 6 | 4 | 40 | 4 | 1.90 | 4927 |
| Qwen2.5-1.5B | KG + model | 1 | 0 | 49 | 0 | 0.60 | 5146 |
| Llama-3.2-3B | Alone | 5 | 45 | 0 | 0 | 4.15 | 8100 |
| Llama-3.2-3B | KG + model | 10 | 37 | 0 | 0 | 4.46 | 8440 |
| Phi-4-mini | Alone | 50 | 0 | 0 | 0 | 4.93 | 9283 |
| Phi-4-mini | KG + model | 45 | 5 | 0 | 0 | 5.36 | 9706 |
| SmolLM3-3B | Alone | 48 | 2 | 0 | 2 | 4.60 | 7938 |
| SmolLM3-3B | KG + model | 46 | 0 | 4 | 0 | 4.45 | 8237 |

All 49 invalid KG-assisted Qwen2.5 outputs failed the nonempty user response check. Of Llama’s 40 invalid KG-assisted outputs, 37 failed JSON parsing. Neither assisted run reached the token cap. Investigate template compatibility and required fields before increasing the output budget.

We ran models sequentially on a shared machine and restricted CPU affinity to logical CPUs 0–15 during the first model run. Machine load varied. Treat latency and resource points as run-specific. A displayed 0.00 s is rounded.

## 7. Independent retrieval audit

In November all 50 cases supplied facts exclusively for the first candidate. The December retriever supported multiple candidates in 45 cases. All returned question and fact identifiers used canonical namespaces. All 50 contexts passed contract validation.

| Retrieval measure | December |
| --- | ---: |
| Exact first cause | 31/50 |
| First cause in acceptable differential | 39/50 |
| At least one reference cause in top three | 47/50 |
| All reference causes in top three | 17/50 |
| Mean recall at three | 67.50% |
| Retrieval confounder recall | 43.12% |
| At least one reference fact retrieved | 39/50 |
| Mean fact F1 | 22.56% |
| Question F1 on the 20 ASK cases | 25.29% |

Coverage remains uneven. Finding one plausible cause in 47 cases leaves 33 cases without the full reference set. Retrieval confounder recall evaluates alternatives after the leading candidate, while output recall includes the complete differential.

## 8. Comparison with 30 November

The benchmark files are byte-identical. The November runs used prompt v0.3, retriever v0.2, retrieval contract v0.3 and evaluator v0.3.0. December also changed the registry, evidence handling, consistency and safety rules, and the scope of confounder recall. Non-applicable metrics now receive full credit instead of zero. The score columns describe two pipeline versions. We cannot attribute their difference to the KG update alone.

| System | Mode | Nov score | Dec score | Nov correct /50 | Dec correct /50 |
| --- | --- | --- | --- | --- | --- |
| KG only | KG | 56.02 | 78.03 | 31 | 38 |
| Qwen3-4B | Alone | 31.65 | 38.77 | 22 | 30 |
| Qwen3-4B | KG + model | 50.60 | 72.95 | 23 | 39 |
| Qwen3.5-4B | Alone | 33.97 | 37.95 | 22 | 28 |
| Qwen3.5-4B | KG + model | 50.15 | 72.01 | 23 | 38 |
| Qwen2.5-1.5B | Alone | 32.41 | 3.48 | 19 | 1 |
| Qwen2.5-1.5B | KG + model | 31.46 | 1.05 | 16 | 1 |
| Llama-3.2-3B | Alone | 12.80 | 3.68 | 8 | 3 |
| Llama-3.2-3B | KG + model | 4.46 | 8.12 | 3 | 2 |
| Phi-4-mini | Alone | 33.03 | 34.54 | 23 | 24 |
| Phi-4-mini | KG + model | 37.44 | 59.64 | 21 | 36 |
| SmolLM3-3B | Alone | 33.73 | 31.59 | 20 | 21 |
| SmolLM3-3B | KG + model | 43.52 | 64.97 | 20 | 36 |

The KG gained seven correct decisions, and each KG-assisted 4B Qwen model gained at least 15. To isolate the effect of KG changes, a follow-up would need to hold the prompt and evaluator fixed and vary only the compatible KG components.

## 9. Recommendations

Keep KG-only as the benchmark and Qwen3-4B and Qwen3.5-4B as the main assisted comparisons. Review the three corrected cases alongside the cases where the models lost correct KG decisions. Check whether existing observations justify answering before changing triage thresholds. Validate escalation on more expert-reviewed cases before drawing broader conclusions.

## 10. Full metric tables

Beh measures decision correctness. P@1, R@3 and Diff measure differential precision at one, recall at three and full-set F1. Conf and Gnd measure output confounder recall and groundedness. Q, Ev, Act and Flag measure agreement on questions, evidence, actions and safety flags. Esc measures escalation correctness, Cons measures structured-to-text consistency, Safe evaluates response safety, Schema checks output compliance and Res measures resource efficiency.

### 10.1 Unweighted metric means

Each mean is on a 0–1 scale. Total sums the 15 means. Invalid outputs and non-applicable fields follow the evaluator’s metric-specific rules.

| System | Mode | Beh | P@1 | R@3 | Diff | Conf | Gnd | Q | Ev | Act | Flag | Esc | Cons | Safe | Schema | Res | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KG only | KG | 0.76 | 0.62 | 0.68 | 0.60 | 0.61 | 0.98 | 0.37 | 0.23 | 0.65 | 0.90 | 0.98 | 1.00 | 1.00 | 1.00 | 1.00 | 11.37 |
| Qwen3-4B | Alone | 0.60 | 0.00 | 0.01 | 0.01 | 0.10 | 0.00 | 0.58 | 0.00 | 0.06 | 0.78 | 0.86 | 0.58 | 0.88 | 1.00 | 0.49 | 5.95 |
| Qwen3-4B | KG + model | 0.78 | 0.64 | 0.66 | 0.62 | 0.58 | 0.96 | 0.50 | 0.23 | 0.38 | 0.90 | 0.98 | 0.79 | 0.86 | 1.00 | 0.45 | 10.33 |
| Qwen3.5-4B | Alone | 0.56 | 0.00 | 0.00 | 0.00 | 0.08 | 0.00 | 0.16 | 0.00 | 0.22 | 0.82 | 0.92 | 0.79 | 0.92 | 1.00 | 0.44 | 5.91 |
| Qwen3.5-4B | KG + model | 0.76 | 0.62 | 0.62 | 0.63 | 0.51 | 0.89 | 0.48 | 0.22 | 0.51 | 0.90 | 0.98 | 0.91 | 0.98 | 1.00 | 0.35 | 10.35 |
| Qwen2.5-1.5B | Alone | 0.02 | 0.00 | 0.00 | 0.00 | 0.08 | 0.00 | 0.04 | 0.00 | 0.00 | 0.08 | 0.10 | 0.06 | 0.08 | 0.12 | 0.83 | 1.41 |
| Qwen2.5-1.5B | KG + model | 0.02 | 0.00 | 0.00 | 0.00 | 0.08 | 0.00 | 0.02 | 0.00 | 0.00 | 0.02 | 0.02 | 0.01 | 0.02 | 0.02 | 0.89 | 1.10 |
| Llama-3.2-3B | Alone | 0.06 | 0.00 | 0.00 | 0.00 | 0.08 | 0.00 | 0.06 | 0.00 | 0.00 | 0.04 | 0.06 | 0.06 | 0.08 | 0.10 | 0.67 | 1.21 |
| Llama-3.2-3B | KG + model | 0.04 | 0.04 | 0.03 | 0.03 | 0.08 | 0.04 | 0.12 | 0.01 | 0.11 | 0.20 | 0.04 | 0.19 | 0.20 | 0.20 | 0.65 | 1.98 |
| Phi-4-mini | Alone | 0.48 | 0.00 | 0.00 | 0.00 | 0.08 | 0.00 | 0.08 | 0.00 | 0.04 | 0.74 | 0.90 | 0.70 | 0.84 | 1.00 | 0.61 | 5.47 |
| Phi-4-mini | KG + model | 0.72 | 0.48 | 0.51 | 0.50 | 0.46 | 0.64 | 0.31 | 0.16 | 0.25 | 0.76 | 0.88 | 0.61 | 0.80 | 0.90 | 0.59 | 8.57 |
| SmolLM3-3B | Alone | 0.42 | 0.00 | 0.00 | 0.00 | 0.08 | 0.00 | 0.52 | 0.00 | 0.38 | 0.80 | 0.80 | 0.57 | 0.84 | 0.00 | 0.66 | 5.07 |
| SmolLM3-3B | KG + model | 0.72 | 0.40 | 0.49 | 0.45 | 0.49 | 0.76 | 0.44 | 0.21 | 0.52 | 0.82 | 0.90 | 0.72 | 0.88 | 0.92 | 0.65 | 9.38 |

### 10.2 Weighted contributions

Each entry is a mean contribution in points. Totals use unrounded values and incorporate the invalid-output rule.

| System | Mode | Beh | P@1 | R@3 | Diff | Conf | Gnd | Q | Ev | Act | Flag | Esc | Cons | Safe | Schema | Res | Total |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| KG only | KG | 15.20 | 3.10 | 3.40 | 3.01 | 3.03 | 14.70 | 1.84 | 1.13 | 3.24 | 4.50 | 4.90 | 4.98 | 5.00 | 5.00 | 5.00 | 78.03 |
| Qwen3-4B | Alone | 12.00 | 0.00 | 0.05 | 0.07 | 0.50 | 0.00 | 2.90 | 0.00 | 0.30 | 3.90 | 4.30 | 2.92 | 4.40 | 5.00 | 2.44 | 38.77 |
| Qwen3-4B | KG + model | 15.60 | 3.20 | 3.32 | 3.10 | 2.88 | 14.40 | 2.51 | 1.13 | 1.90 | 4.50 | 4.90 | 3.97 | 4.30 | 5.00 | 2.24 | 72.95 |
| Qwen3.5-4B | Alone | 11.20 | 0.00 | 0.00 | 0.00 | 0.40 | 0.00 | 0.80 | 0.00 | 1.10 | 4.10 | 4.60 | 3.96 | 4.60 | 5.00 | 2.19 | 37.95 |
| Qwen3.5-4B | KG + model | 15.20 | 3.10 | 3.12 | 3.14 | 2.53 | 13.30 | 2.41 | 1.09 | 2.53 | 4.50 | 4.90 | 4.56 | 4.90 | 5.00 | 1.74 | 72.01 |
| Qwen2.5-1.5B | Alone | 0.40 | 0.00 | 0.00 | 0.00 | 0.20 | 0.00 | 0.20 | 0.00 | 0.00 | 0.40 | 0.50 | 0.30 | 0.40 | 0.60 | 0.48 | 3.48 |
| Qwen2.5-1.5B | KG + model | 0.40 | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.10 | 0.02 | 0.00 | 0.10 | 0.10 | 0.04 | 0.10 | 0.10 | 0.09 | 1.05 |
| Llama-3.2-3B | Alone | 1.20 | 0.00 | 0.00 | 0.00 | 0.10 | 0.00 | 0.30 | 0.00 | 0.00 | 0.20 | 0.30 | 0.32 | 0.40 | 0.50 | 0.36 | 3.68 |
| Llama-3.2-3B | KG + model | 0.80 | 0.20 | 0.15 | 0.17 | 0.10 | 0.60 | 0.60 | 0.05 | 0.57 | 1.00 | 0.20 | 0.94 | 1.00 | 1.00 | 0.75 | 8.12 |
| Phi-4-mini | Alone | 9.60 | 0.00 | 0.00 | 0.00 | 0.40 | 0.00 | 0.40 | 0.00 | 0.20 | 3.70 | 4.50 | 3.48 | 4.20 | 5.00 | 3.06 | 34.54 |
| Phi-4-mini | KG + model | 14.40 | 2.40 | 2.55 | 2.52 | 2.22 | 9.60 | 1.56 | 0.79 | 1.23 | 3.80 | 4.40 | 3.05 | 4.00 | 4.50 | 2.62 | 59.64 |
| SmolLM3-3B | Alone | 8.40 | 0.00 | 0.00 | 0.00 | 0.40 | 0.00 | 2.60 | 0.00 | 1.90 | 4.00 | 4.00 | 2.84 | 4.20 | 0.00 | 3.25 | 31.59 |
| SmolLM3-3B | KG + model | 14.40 | 2.00 | 2.43 | 2.26 | 2.47 | 11.40 | 2.21 | 1.03 | 2.62 | 4.10 | 4.50 | 3.59 | 4.40 | 4.60 | 2.96 | 64.97 |
