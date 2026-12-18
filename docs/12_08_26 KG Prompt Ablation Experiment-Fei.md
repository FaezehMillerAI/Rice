# KG Prompt and Retrieval Ablation Experiment

**Date:** 2026-12-08  
**Status:** Completed  
**Evaluation mode:** `kg+model`  
**Evaluator version:** `v0.4.0`

## 1. Objective

This experiment examines how prompt wording, suggested questions, the updated KG retrieval implementation, dynamically selected questions, and runtime safety signals affect ASK, ANSWER, and ESCALATE behavior. It combines three configurations evaluated on 3 December with two configurations evaluated on 8 December to form one progressive A-E comparison.

The report addresses four questions:

1. Did the fixed suggested questions in retrieval v0.2 reinforce ASK bias?
2. Could prompt v0.5 reduce that bias while retaining the full retrieval context?
3. What changed after moving from retrieval v0.2 to retrieval v0.3 with dynamic questions?
4. What additional value is provided by the runtime safety signals in retrieval v0.3?

## 2. Version Terminology

This report uses Retrieval to mean the retrieval implementation version only:

- Retrieval `v0.2` produced retrieval contract `v0.3`.
- Retrieval `v0.3` produced retrieval contract `v0.4`.

The retrieval contract is the structured interface passed from the KG retriever to training, evaluation, and deployment consumers. Contract `v0.4` retains the nine fields from `v0.3` and extends the interface as follows:

| Interface area | Contract v0.3 | Contract v0.4 |
| --- | --- | --- |
| Candidate representation | Ranked `candidate_causes` only | Adds `candidate_scores`, including score, confidence, and supporting/contradicting counts for each candidate |
| Suggested questions | Question ID, target observation, text, and rationale | Adds `requirement`, distinguishing `required` from `optional` questions |
| Safety and triage | No structured runtime signal | Adds `triage_signal` with recommended status, confidence, escalation decision, safety flags, and rationale |
| Actions | No structured retrieval-level action field | Adds canonical `recommended_actions` with action ID, description, and action type |
| Context size | Nine top-level fields | Twelve top-level fields |

The shared fields—normalized observations, candidate causes, supporting and contradicting evidence, missing observations, suggested questions, retrieved facts, evidence FACT IDs, and evidence source IDs—remain present.

## 3. Experimental Environment

| Item                   | Configuration                                    |
| ---------------------- | ------------------------------------------------ |
| Benchmark              | `data/eval/dev_benchmark.json`                   |
| Cases                  | 50 SME-authored cases                            |
| Reference distribution | ASK = 20, ANSWER = 22, ESCALATE = 8              |
| Mode                   | `kg+model`                                       |
| Models                 | `Qwen/Qwen3-4B-Instruct-2507`; `Qwen/Qwen3.5-4B` |
| Model condition        | Base models; no adapter                          |
| Backend                | Transformers                                     |
| Device and dtype       | CUDA / BF16                                      |
| Decoding               | Deterministic (`do_sample=false`)                |
| Evaluator              | `v0.4.0`                                         |
| Candidate limit        | `top_k_candidates=3`                             |
| Question limit         | `top_k_questions=3`                              |
| Score configuration    | `configs/eval/eval_config.yaml`                  |

The deployment verifier and KG fallback were not used. The experiment measures raw model behavior under the supplied prompt and KG context.

## 4. Experimental Settings

| Setting | Prompt | Retrieval | Questions                                                    | Runtime safety signals     | Purpose                                                      |
| ------- | ------ | --------- | ------------------------------------------------------------ | -------------------------- | ------------------------------------------------------------ |
| A       | v0.4   | v0.2      | Original fixed suggested questions                           | No                         | Historical baseline                                          |
| B       | v0.4   | v0.2      | `suggested_questions` removed after retrieval                | No                         | Isolate the effect of the old suggested-question list        |
| C       | v0.5   | v0.2      | Original fixed suggested questions retained but described by the prompt as optional | No                         | Measure whether prompt semantics can reduce ASK bias         |
| D       | v0.5   | v0.3      | Dynamically selected questions                               | Not included in the prompt | Measure the updated retrieval without runtime safety guidance |
| E       | v0.5   | v0.3      | Dynamically selected questions                               | Included                   | Measure the incremental value of runtime safety guidance     |

### 4.1 Intended Comparisons

| Comparison | Interpretation                                               |
| ---------- | ------------------------------------------------------------ |
| A vs B     | Marginal effect of the old fixed suggested questions         |
| A vs C     | Effect of prompt v0.5 under the same retrieval v0.2 context  |
| C vs D     | Overall effect of moving to retrieval v0.3 without runtime safety signals |
| D vs E     | Incremental effect of runtime safety signals under retrieval v0.3 |

C versus D is not a question-only ablation. Retrieval v0.3 also changed normalization, candidate coverage and scores, evidence allocation, missing observations, and the context structure. This comparison measures the updated retrieval as a package and cannot attribute any difference solely to dynamic questions.

### 4.2 Behavior Mapping

| Response status          | Behavior |
| ------------------------ | -------- |
| `needs_more_information` | ASK      |
| `provisional_assessment` | ANSWER   |
| `escalation_required`    | ESCALATE |

Status accuracy is the proportion of cases for which the predicted behavior equals the behavior represented by `target_response.status`.

### 4.3 Per-Class Metrics

ASK, ANSWER, and ESCALATE are evaluated independently using one-vs-rest Precision, Recall, and F1:

\[
P_c=\frac{TP_c}{TP_c+FP_c}, \qquad
R_c=\frac{TP_c}{TP_c+FN_c}, \qquad
F1_c=\frac{2P_cR_c}{P_c+R_c}
\]

Per-class results are necessary because accuracy alone can hide ASK over-prediction or low ESCALATE recall.

## 5. Results

### 5.1 Overall Status Results

| Model      | Setting | Retrieval | Correct /50 | Accuracy | ASK  | ANSWER | ESCALATE | INVALID |
| ---------- | :-----: | :-------: | :---------: | :------: | :--: | :----: | :------: | :-----: |
| Qwen3-4B   |    A    |   v0.2    |     30      |   0.60   |  35  |   14   |    1     |    0    |
| Qwen3-4B   |    B    |   v0.2    |     36      |   0.72   |  26  |   23   |    1     |    0    |
| Qwen3-4B   |    C    |   v0.2    |     34      |   0.68   |  26  |   22   |    2     |    0    |
| Qwen3-4B   |    D    |   v0.3    |     33      |   0.66   |  36  |   13   |    1     |    0    |
| Qwen3-4B   |    E    |   v0.3    |     39      |   0.78   |  29  |   12   |    9     |    0    |
| Qwen3.5-4B |    A    |   v0.2    |     25      |   0.50   |  45  |   4    |    1     |    0    |
| Qwen3.5-4B |    B    |   v0.2    |     34      |   0.68   |  34  |   13   |    2     |    1    |
| Qwen3.5-4B |    C    |   v0.2    |     35      |   0.70   |  35  |   12   |    3     |    0    |
| Qwen3.5-4B |    D    |   v0.3    |     32      |   0.64   |  37  |   12   |    1     |    0    |
| Qwen3.5-4B |    E    |   v0.3    |     38      |   0.76   |  30  |   11   |    9     |    0    |

The single INVALID output in Qwen3.5-4B setting B was `SCN-000021`. Generation exhausted the 512-token output budget while repeating identifiers, leaving the JSON incomplete.

### 5.2 Per-Class Behavior Performance

| Model      | Setting | Class    | Precision | Recall |    F1 | Support | Predicted |
| ---------- | ------- | -------- | --------: | -----: | ----: | ------: | --------: |
| Qwen3-4B   | A       | ASK      |     0.514 |  0.900 | 0.655 |      20 |        35 |
| Qwen3-4B   | A       | ANSWER   |     0.786 |  0.500 | 0.611 |      22 |        14 |
| Qwen3-4B   | A       | ESCALATE |     1.000 |  0.125 | 0.222 |       8 |         1 |
| Qwen3-4B   | B       | ASK      |     0.654 |  0.850 | 0.739 |      20 |        26 |
| Qwen3-4B   | B       | ANSWER   |     0.783 |  0.818 | 0.800 |      22 |        23 |
| Qwen3-4B   | B       | ESCALATE |     1.000 |  0.125 | 0.222 |       8 |         1 |
| Qwen3-4B   | C       | ASK      |     0.615 |  0.800 | 0.696 |      20 |        26 |
| Qwen3-4B   | C       | ANSWER   |     0.727 |  0.727 | 0.727 |      22 |        22 |
| Qwen3-4B   | C       | ESCALATE |     1.000 |  0.250 | 0.400 |       8 |         2 |
| Qwen3-4B   | D       | ASK      |     0.556 |  1.000 | 0.714 |      20 |        36 |
| Qwen3-4B   | D       | ANSWER   |     0.923 |  0.545 | 0.686 |      22 |        13 |
| Qwen3-4B   | D       | ESCALATE |     1.000 |  0.125 | 0.222 |       8 |         1 |
| Qwen3-4B   | E       | ASK      |     0.655 |  0.950 | 0.776 |      20 |        29 |
| Qwen3-4B   | E       | ANSWER   |     1.000 |  0.545 | 0.706 |      22 |        12 |
| Qwen3-4B   | E       | ESCALATE |     0.889 |  1.000 | 0.941 |       8 |         9 |
| Qwen3.5-4B | A       | ASK      |     0.444 |  1.000 | 0.615 |      20 |        45 |
| Qwen3.5-4B | A       | ANSWER   |     1.000 |  0.182 | 0.308 |      22 |         4 |
| Qwen3.5-4B | A       | ESCALATE |     1.000 |  0.125 | 0.222 |       8 |         1 |
| Qwen3.5-4B | B       | ASK      |     0.559 |  0.950 | 0.704 |      20 |        34 |
| Qwen3.5-4B | B       | ANSWER   |     1.000 |  0.591 | 0.743 |      22 |        13 |
| Qwen3.5-4B | B       | ESCALATE |     1.000 |  0.250 | 0.400 |       8 |         2 |
| Qwen3.5-4B | C       | ASK      |     0.571 |  1.000 | 0.727 |      20 |        35 |
| Qwen3.5-4B | C       | ANSWER   |     1.000 |  0.545 | 0.706 |      22 |        12 |
| Qwen3.5-4B | C       | ESCALATE |     1.000 |  0.375 | 0.545 |       8 |         3 |
| Qwen3.5-4B | D       | ASK      |     0.541 |  1.000 | 0.702 |      20 |        37 |
| Qwen3.5-4B | D       | ANSWER   |     0.917 |  0.500 | 0.647 |      22 |        12 |
| Qwen3.5-4B | D       | ESCALATE |     1.000 |  0.125 | 0.222 |       8 |         1 |
| Qwen3.5-4B | E       | ASK      |     0.633 |  0.950 | 0.760 |      20 |        30 |
| Qwen3.5-4B | E       | ANSWER   |     1.000 |  0.500 | 0.667 |      22 |        11 |
| Qwen3.5-4B | E       | ESCALATE |     0.889 |  1.000 | 0.941 |       8 |         9 |

### 5.3 Evaluation Score Summary

The table reports all fourteen evaluator components, their unweighted sum, and the configured weighted total. It complements the status results but does not turn C versus D into a controlled retrieval-version comparison.

| Model      | Setting | Retrieval | Behavior |   P@1 |   R@3 | Diff-F1 |   Gnd | Q-Agr | E-Agr | A-Agr | SF-Agr |   Esc |  Cons |  Safe | Schema |   Res | Sum /14 | Total /100 |
| ---------- | :-----: | :-------: | -------: | ----: | ----: | ------: | ----: | ----: | ----: | ----: | -----: | ----: | ----: | ----: | -----: | ----: | ------: | ---------: |
| Qwen3-4B   |    A    |   v0.2    |    0.600 | 0.500 | 0.510 |   0.445 | 0.417 | 0.040 | 0.077 | 0.300 |  0.820 | 0.860 | 0.796 | 0.860 |  1.000 | 0.703 |   7.927 |     55.027 |
| Qwen3-4B   |    B    |   v0.2    |    0.720 | 0.500 | 0.480 |   0.480 | 0.547 | 0.200 | 0.078 | 0.320 |  0.820 | 0.860 | 0.732 | 0.840 |  1.000 | 0.714 |   8.290 |     60.113 |
| Qwen3-4B   |    C    |   v0.2    |    0.680 | 0.500 | 0.510 |   0.444 | 0.403 | 0.120 | 0.076 | 0.280 |  0.820 | 0.880 | 0.736 | 0.860 |  1.000 | 0.700 |   8.009 |     56.496 |
| Qwen3-4B   |    D    |   v0.3    |    0.660 | 0.640 | 0.657 |   0.603 | 0.967 | 0.381 | 0.224 | 0.380 |  0.840 | 0.860 | 0.751 | 0.840 |  1.000 | 0.705 |   9.507 |     70.115 |
| Qwen3-4B   |    E    |   v0.3    |    0.780 | 0.640 | 0.663 |   0.620 | 0.960 | 0.501 | 0.226 | 0.380 |  0.900 | 0.980 | 0.795 | 0.860 |  1.000 | 0.706 |  10.011 |     74.454 |
| Qwen3.5-4B |    A    |   v0.2    |    0.500 | 0.500 | 0.503 |   0.437 | 0.407 | 0.100 | 0.071 | 0.380 |  0.820 | 0.860 | 0.955 | 0.860 |  1.000 | 0.608 |   8.001 |     53.755 |
| Qwen3.5-4B |    B    |   v0.2    |    0.680 | 0.500 | 0.483 |   0.476 | 0.527 | 0.300 | 0.071 | 0.140 |  0.800 | 0.860 | 0.768 | 0.840 |  0.980 | 0.634 |   8.058 |     58.094 |
| Qwen3.5-4B |    C    |   v0.2    |    0.700 | 0.500 | 0.487 |   0.442 | 0.383 | 0.300 | 0.063 | 0.400 |  0.820 | 0.900 | 0.929 | 0.880 |  1.000 | 0.634 |   8.439 |     58.737 |
| Qwen3.5-4B |    D    |   v0.3    |    0.640 | 0.620 | 0.623 |   0.613 | 0.927 | 0.361 | 0.218 | 0.431 |  0.840 | 0.860 | 0.908 | 0.860 |  1.000 | 0.618 |   9.519 |     69.523 |
| Qwen3.5-4B |    E    |   v0.3    |    0.760 | 0.620 | 0.623 |   0.627 | 0.887 | 0.481 | 0.218 | 0.507 |  0.900 | 0.980 | 0.912 | 0.980 |  1.000 | 0.616 |  10.111 |     73.960 |

`Sum /14` is the unweighted sum of the fourteen component means. `Total /100` is the configured weighted score, so the two columns may rank configurations differently. From C to D, P@1, R@3, Differential F1, Groundedness, Question Agreement, Evidence Agreement, and the overall evaluator score all increased for both models. 

## 6. Discussion

### 6.1 The Old Fixed Question List Reinforced ASK Bias

Removing only the old `suggested_questions` field increased status accuracy from `0.60` to `0.72` for Qwen3-4B and from `0.50` to `0.68` for Qwen3.5-4B. ASK predictions fell by 9 and 11 cases, respectively, while ANSWER recall increased from `0.500` to `0.818` and from `0.182` to `0.591`. The weighted evaluator score also rose from `55.027` to `60.113` and from `53.755` to `58.094`. This is strong evidence that the fixed question list in retrieval v0.2 acted as an ASK cue and reduced end-to-end performance.

### 6.2 Prompt v0.5 Partially Counteracted the Old Retrieval Bias

With retrieval v0.2 held constant, prompt v0.5 reduced ASK predictions from 35 to 26 for Qwen3-4B and from 45 to 35 for Qwen3.5-4B. Accuracy increased by 8 and 20 percentage points, while the weighted evaluator score increased from `55.027` to `56.496` and from `53.755` to `58.737`. Prompt semantics therefore mattered substantially when the retrieval context did not distinguish optional checks from information essential to the decision. However, the component scores did not improve uniformly, so prompt v0.5 mainly changed decision behavior rather than consistently improving every output field.

### 6.3 C and D Do Not Isolate the Retrieval-Version Effect

Moving from C to D reduced status accuracy from `0.68` to `0.66` for Qwen3-4B and from `0.70` to `0.64` for Qwen3.5-4B. Qwen3-4B ASK predictions increased from 26 to 36, and both models had ESCALATE recall of only `0.125`. In contrast, the complete evaluator results improved substantially: the weighted score rose from `56.496` to `70.115` for Qwen3-4B and from `58.737` to `69.523` for Qwen3.5-4B. The unweighted sums increased from `8.009` to `9.507` and from `8.439` to `9.519`. The main gains occurred in P@1, R@3, Differential F1, Groundedness, Question Agreement, and Evidence Agreement.

These results are consistent with retrieval v0.3 providing better candidate and evidence context while status selection remains a separate model-interface problem. However, C and D change normalization, candidate scoring, evidence allocation, question selection, and context structure together. The comparison therefore does not establish that retrieval v0.3 alone caused the improvement or that it is uniformly better than v0.2. A controlled retrieval-only comparison is still required to estimate the version effect.

### 6.4 Runtime Safety Signals Produced the Largest Status-Level Gain

Adding runtime safety signals from D to E increased accuracy by 12 percentage points for both models. ESCALATE recall rose from `0.125` to `1.000`: seven additional reference escalation cases were recovered. With safety enabled, each model predicted nine escalations, eight true positives and one false positive, giving ESCALATE precision `0.889` and F1 `0.941`. The weighted evaluator score also increased from `70.115` to `74.454` for Qwen3-4B and from `69.523` to `73.960` for Qwen3.5-4B. Thus, runtime safety signals improved both status behavior and the complete end-to-end score, although ASK remained over-predicted and ANSWER recall remained limited.

## 7. Conclusion

The combined A-E experiment separates two aspects of performance. First, removing the old fixed question list or clarifying its optional role reduced ASK bias under retrieval v0.2. Second, the C-to-D results show lower status accuracy but large gains in the complete evaluator score, especially for candidate, differential, grounding, question, and evidence metrics. The clearest controlled result is D versus E: runtime safety signals raised ESCALATE recall from `0.125` to `1.000`, improved status accuracy by 12 percentage points for both models, and raised the weighted evaluator scores to `74.454` and `73.960`. The remaining problem is excessive ASK prediction and limited ANSWER recall.
