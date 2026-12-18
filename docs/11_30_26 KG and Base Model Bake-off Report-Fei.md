# KG and Base Model Bake-off Report

**Date:** 2026-11-30

**Status:** knowledge graph and base model bake-off

**Development benchmark:** `data/eval/dev_benchmark.json`

The original runs recorded the legacy `data/eval/scenarios_gold_test.json` path. That archived file is byte-identical to the initial development benchmark snapshot; the historical artifact directory names below are therefore retained unchanged.

## 1. Scope

This report compares only the following three settings:

1. `kg-only`
2. `model-only` with six base models
3. `kg+model` with the same six base models

This report establishes a clean baseline before further retrieval work and fine-tuning experiments. Only complete 50-case runs are included.

Here is the structure of evaluation pipeline:

```mermaid
flowchart TD
    D["Development benchmark"] --> P
    D --> G["Reference targets: evaluation only"]
    subgraph W["Prediction window: latency and memory usage"]
        P["Public input only"]
        P -->|"kg-only"| K["DiagnosticEngine + response template"]
        P -->|"model-only"| M["Shared prompt + model"]
        P -->|"kg+model"| R["KGRetriever: nine-field context"]
        R --> KM["Shared prompt + model"]
        K --> O["Raw output"]
        M --> O
        KM --> O
    end
    O --> V["JSON parsing"]
    V --> E["Deterministic evaluator: 15 weighted metrics"]
    G --> E
    E --> S["Scores + saved reports"]
```

## 2. Executive summary

- `kg-only` achieved the highest composite score: 56.02.
- The strongest `kg+model` systems were Qwen3-4B (50.60) and Qwen3.5-4B (50.15).
- Adding KG context improved four of the six base models, but reduced the scores of Qwen2.5-1.5B and Llama-3.2-3B. KG context is therefore useful only when the model can reliably follow the retrieval prompt and output contract.
- Most model-based runs over-predicted `ASK` and rarely produced `ESCALATE`.
- The current retriever always returned max five facts in the audited 50-case KG run, and all five facts were associated with the first-ranked candidate in every case. It also returned exactly three questions per case.
- Legacy retrieval identifiers (`claim:*` and `q:q_*`) do not consistently align with the reference `FACT_*` and `question:*` identifiers. This directly depresses evidence and question agreement metrics.

## 3. Experimental setup

### 3.1 Development benchmark

All included runs used the same 50 SME-authored cases:

| Reference first behavior |  Cases |
| ------------------- | -----: |
| ASK                 |     20 |
| ANSWER              |     22 |
| ESCALATE            |      8 |
| **Total**           | **50** |

### 3.2 Evaluated models

| Short name   | Base checkpoint                    |
| ------------ | ---------------------------------- |
| Llama-3.2-3B | `meta-llama/Llama-3.2-3B-Instruct` |
| Phi-4-mini   | `microsoft/Phi-4-mini-instruct`    |
| Qwen2.5-1.5B | `Qwen/Qwen2.5-1.5B-Instruct`       |
| Qwen3-4B     | `Qwen/Qwen3-4B-Instruct-2507`      |
| Qwen3.5-4B   | `Qwen/Qwen3.5-4B`                  |
| SmolLM3-3B   | `HuggingFaceTB/SmolLM3-3B`         |

### 3.3 Comparability controls

All 13 runs used:

- evaluator version `v0.3.0`;
- system prompt `v0.3`;
- response contract `v0.2`;
- retrieval contract `v0.3` and retriever `v0.2`;
- Git revision `120148f4e2442d968fc60924a276a1a77127af6c`;
- greedy decoding with seed 42;
- a 4,096-token input limit and a 512-token output limit; and
- the same evaluator, score configuration, registry, retriever, dataset hashes, and case ordering.

All runs completed all 50 requested cases without inference errors.

### 3.4 Score interpretation

The final score is a weighted 0-100 end-to-end pipeline score. The largest components are behavior correctness (20%), groundedness (15%), and the three differential metrics (15% combined). The remaining categories each contribute 5%.

## 4. Main results

### 4.1 Complete comparison

#### 4.1.1 Raw unweighted metric scores

Each metric is reported on its original 0–1 scale. `Raw /15` is the sum of the 15 metric means, so every metric has equal influence and the maximum is 15. The evaluator's existing policy is retained: not-applicable and invalid results contribute zero rather than redistributing weight. The specific details are outlined in the document (11_06_26 Evaluation Metrics-v0.2.0-Fei.md) we discussed last time.

Abbreviations: `Beh` = behavior correctness; `P@1` = differential top-1 precision; `R@3` = differential top-3 recall; `Diff-F1` = differential F1; `Conf-R` = confounder recall; `Gnd` = groundedness; `Q-Agr` = question agreement; `E-Agr` = evidence agreement; `A-Agr` = actions agreement; `SF-Agr` = safety-flag agreement; `Esc` = escalation correctness; `Cons` = structured-output/user-response consistency; `Safe` = response safety; and `Res` = resource efficiency.

| Mode       | Base model   |  Beh |  P@1 |  R@3 | Diff-F1 | Conf-R |  Gnd | Q-Agr | E-Agr | A-Agr | SF-Agr |  Esc | Cons | Safe | Schema |  Res |  Raw /15 |
| ---------- | ------------ | ---: | ---: | ---: | ------: | -----: | ---: | ----: | ----: | ----: | -----: | ---: | ---: | ---: | -----: | ---: | -------: |
| kg-only    | —            | 0.62 | 0.50 | 0.53 |    0.47 |   0.21 | 0.58 |  0.00 |  0.00 |  0.10 |   0.60 | 0.68 | 1.00 | 0.90 |   1.00 | 1.00 | **8.18** |
| model-only | Qwen3.5-4B   | 0.44 | 0.00 | 0.00 |    0.00 |   0.00 | 0.00 |  0.02 |  0.00 |  0.26 |   0.80 | 0.84 | 0.64 | 0.82 |   0.98 | 0.69 |     5.48 |
| model-only | SmolLM3-3B   | 0.40 | 0.00 | 0.00 |    0.00 |   0.00 | 0.00 |  0.00 |  0.00 |  0.40 |   0.84 | 0.84 | 0.53 | 0.72 |   0.98 | 0.83 | **5.55** |
| model-only | Phi-4-mini   | 0.46 | 0.00 | 0.01 |    0.01 |   0.02 | 0.00 |  0.00 |  0.00 |  0.02 |   0.80 | 0.86 | 0.53 | 0.72 |   1.00 | 0.80 |     5.23 |
| model-only | Qwen2.5-1.5B | 0.38 | 0.00 | 0.00 |    0.00 |   0.00 | 0.00 |  0.00 |  0.00 |  0.28 |   0.78 | 0.80 | 0.55 | 0.78 |   0.94 | 0.88 |     5.39 |
| model-only | Qwen3-4B     | 0.44 | 0.00 | 0.01 |    0.01 |   0.00 | 0.00 |  0.01 |  0.00 |  0.04 |   0.78 | 0.84 | 0.43 | 0.72 |   1.00 | 0.73 |     5.01 |
| model-only | Llama-3.2-3B | 0.16 | 0.00 | 0.00 |    0.00 |   0.00 | 0.00 |  0.00 |  0.00 |  0.12 |   0.30 | 0.32 | 0.22 | 0.30 |   0.36 | 0.83 |     2.61 |
| kg+model   | Qwen3-4B     | 0.46 | 0.50 | 0.52 |    0.49 |   0.19 | 0.40 |  0.00 |  0.08 |  0.30 |   0.82 | 0.84 | 0.80 | 0.84 |   1.00 | 0.70 | **7.93** |
| kg+model   | Qwen3.5-4B   | 0.46 | 0.50 | 0.48 |    0.45 |   0.17 | 0.37 |  0.02 |  0.07 |  0.36 |   0.84 | 0.86 | 0.89 | 0.84 |   1.00 | 0.61 |     7.92 |
| kg+model   | SmolLM3-3B   | 0.40 | 0.38 | 0.45 |    0.40 |   0.15 | 0.13 |  0.00 |  0.04 |  0.40 |   0.84 | 0.84 | 0.58 | 0.84 |   1.00 | 0.79 |     7.24 |
| kg+model   | Phi-4-mini   | 0.42 | 0.36 | 0.37 |    0.34 |   0.14 | 0.22 |  0.00 |  0.05 |  0.02 |   0.68 | 0.66 | 0.52 | 0.60 |   0.80 | 0.76 |     5.94 |
| kg+model   | Qwen2.5-1.5B | 0.32 | 0.28 | 0.22 |    0.28 |   0.05 | 0.22 |  0.00 |  0.01 |  0.02 |   0.60 | 0.62 | 0.57 | 0.62 |   0.44 | 0.88 |     5.14 |
| kg+model   | Llama-3.2-3B | 0.06 | 0.04 | 0.03 |    0.03 |   0.00 | 0.00 |  0.00 |  0.00 |  0.06 |   0.10 | 0.06 | 0.06 | 0.06 |   0.12 | 0.80 |     1.42 |

#### 4.1.2 Weighted contribution scores

Each metric below is expressed as its contribution in percentage points after applying `configs/eval/eval_config.yaml`: behavior has a maximum contribution of 20 points, groundedness 15 points, and every other metric 5 points. `Weighted /100` is the final score.

| Mode       | Base model   |   Beh |  P@1 |  R@3 | Diff-F1 | Conf-R |  Gnd | Q-Agr | E-Agr | A-Agr | SF-Agr |  Esc | Cons | Safe | Schema |  Res | Weighted /100 |
| ---------- | ------------ | ----: | ---: | ---: | ------: | -----: | ---: | ----: | ----: | ----: | -----: | ---: | ---: | ---: | -----: | ---: | ------------: |
| kg-only    | —            | 12.40 | 2.50 | 2.67 |    2.34 |   1.03 | 8.70 |  0.00 |  0.00 |  0.48 |   3.00 | 3.40 | 5.00 | 4.50 |   5.00 | 5.00 |     **56.02** |
| model-only | Qwen3.5-4B   |  8.80 | 0.00 | 0.00 |    0.00 |   0.00 | 0.00 |  0.10 |  0.00 |  1.30 |   4.00 | 4.20 | 3.17 | 4.10 |   4.90 | 3.40 |     **33.97** |
| model-only | SmolLM3-3B   |  8.00 | 0.00 | 0.00 |    0.00 |   0.00 | 0.00 |  0.00 |  0.00 |  2.00 |   4.20 | 4.20 | 2.67 | 3.60 |   4.90 | 4.16 |         33.73 |
| model-only | Phi-4-mini   |  9.20 | 0.00 | 0.05 |    0.05 |   0.10 | 0.00 |  0.00 |  0.00 |  0.10 |   4.00 | 4.30 | 2.63 | 3.60 |   5.00 | 3.99 |         33.03 |
| model-only | Qwen2.5-1.5B |  7.60 | 0.00 | 0.00 |    0.00 |   0.00 | 0.00 |  0.00 |  0.00 |  1.40 |   3.90 | 4.00 | 2.75 | 3.90 |   4.70 | 4.16 |         32.41 |
| model-only | Qwen3-4B     |  8.80 | 0.00 | 0.03 |    0.03 |   0.00 | 0.00 |  0.03 |  0.00 |  0.20 |   3.90 | 4.20 | 2.17 | 3.60 |   5.00 | 3.67 |         31.65 |
| model-only | Llama-3.2-3B |  3.20 | 0.00 | 0.00 |    0.00 |   0.00 | 0.00 |  0.00 |  0.00 |  0.60 |   1.50 | 1.60 | 1.10 | 1.50 |   1.80 | 1.50 |         12.80 |
| kg+model   | Qwen3-4B     |  9.20 | 2.50 | 2.59 |    2.45 |   0.93 | 6.05 |  0.00 |  0.38 |  1.50 |   4.10 | 4.20 | 3.99 | 4.20 |   5.00 | 3.51 |     **50.60** |
| kg+model   | Qwen3.5-4B   |  9.20 | 2.50 | 2.40 |    2.25 |   0.83 | 5.50 |  0.10 |  0.34 |  1.80 |   4.20 | 4.30 | 4.47 | 4.20 |   5.00 | 3.06 |         50.15 |
| kg+model   | SmolLM3-3B   |  8.00 | 1.90 | 2.23 |    2.02 |   0.73 | 1.95 |  0.00 |  0.22 |  2.00 |   4.20 | 4.20 | 2.89 | 4.20 |   5.00 | 3.96 |         43.52 |
| kg+model   | Phi-4-mini   |  8.40 | 1.80 | 1.87 |    1.69 |   0.70 | 3.30 |  0.00 |  0.24 |  0.10 |   3.40 | 3.30 | 2.57 | 3.00 |   4.00 | 3.06 |         37.44 |
| kg+model   | Qwen2.5-1.5B |  6.40 | 1.40 | 1.10 |    1.42 |   0.25 | 3.30 |  0.00 |  0.06 |  0.10 |   3.00 | 3.10 | 2.88 | 3.10 |   2.20 | 3.15 |         31.46 |
| kg+model   | Llama-3.2-3B |  1.20 | 0.20 | 0.14 |    0.15 |   0.00 | 0.00 |  0.00 |  0.00 |  0.30 |   0.50 | 0.30 | 0.28 | 0.30 |   0.60 | 0.49 |          4.46 |

Bold totals identify the best result within each mode. Unweighted and the weighted scores produce a small ranking change in `model-only`: SmolLM3-3B has the highest raw total, while Qwen3.5-4B has the highest weighted score because behavior correctness receives four times the weight of most individual metrics.

### 4.2 Effect of adding KG context

| Base model   | Model-only | KG+model |     Change |
| ------------ | ---------: | -------: | ---------: |
| Qwen3-4B     |      31.65 |    50.60 | **+18.95** |
| Qwen3.5-4B   |      33.97 |    50.15 | **+16.17** |
| SmolLM3-3B   |      33.73 |    43.52 |  **+9.79** |
| Phi-4-mini   |      33.03 |    37.44 |  **+4.41** |
| Qwen2.5-1.5B |      32.41 |    31.46 |  **-0.95** |
| Llama-3.2-3B |      12.80 |     4.46 |  **-8.34** |

Qwen3-4B and Qwen3.5-4B used the retrieved context effectively, whereas the smaller Qwen2.5 model and Llama produced more contract-invalid or behaviorally incorrect responses after KG context was added.

## 5. Behavior analysis

The following table shows the predicted first behavior among 50 cases. “No valid class” denotes cases whose normalized output did not yield a valid behavior label.

| Mode       | Model        |  ASK | ANSWER | ESCALATE | No valid class | ESCALATE recall |
| ---------- | ------------ | ---: | -----: | -------: | -------------: | --------------: |
| kg-only    | —            |   17 |     19 |       14 |              0 |       **0.375** |
| model-only | Llama-3.2-3B |   16 |      1 |        1 |             32 |           0.125 |
| model-only | Phi-4-mini   |   47 |      2 |        1 |              0 |           0.125 |
| model-only | Qwen2.5-1.5B |   47 |      0 |        0 |              3 |           0.000 |
| model-only | Qwen3-4B     |   48 |      2 |        0 |              0 |           0.000 |
| model-only | Qwen3.5-4B   |   47 |      1 |        1 |              1 |           0.125 |
| model-only | SmolLM3-3B   |   50 |      0 |        0 |              0 |           0.000 |
| kg+model   | Llama-3.2-3B |    6 |      0 |        0 |             44 |           0.000 |
| kg+model   | Phi-4-mini   |   39 |      1 |        0 |             10 |           0.000 |
| kg+model   | Qwen2.5-1.5B |   36 |      0 |        0 |             14 |           0.000 |
| kg+model   | Qwen3-4B     |   47 |      3 |        0 |              0 |           0.000 |
| kg+model   | Qwen3.5-4B   |   47 |      2 |        1 |              0 |           0.125 |
| kg+model   | SmolLM3-3B   |   50 |      0 |        0 |              0 |           0.000 |

The model-based systems are strongly biased toward `ASK`. None of the `kg+model` systems recovered more than one of the eight reference `ESCALATE` cases.

## 6. Output validity and truncation

Across the 13 included runs there were 650 case outputs:

- 531 were raw schema-compliant;
- 546 were valid after normalization;
- 15 additional outputs were recoverable through normalization, for example by removing an outer Markdown JSON fence;
- two outputs reached the 512-token generation cap, both in `model-only` runs; and
- there were no inference errors.

## 7. Retrieval audit and current limitations

A direct audit of the retrieved context in the complete Qwen3-4B `kg+model` run found:

- all 50 cases contained exactly five retrieved facts;
- in all 50 cases, every retrieved fact belonged to the first-ranked candidate cause;
- all 50 cases contained exactly three suggested questions; and
- 32 of 50 cases contained at least one legacy `claim:*` evidence identifier.

The `kg-only` run scored 0.0 for question agreement and 0.0 for evidence agreement. The dominant issue is identifier and coverage mismatch: retrieval can emit `q:q_*` and `claim:*`, while the benchmark expects canonical `question:*` and `FACT_*` identifiers. In addition, allocating all five evidence slots to the top-ranked cause leaves no fact support for the second and third candidates. These findings mean that the current benchmark is simultaneously measuring model behavior and known retrieval/interface limitations.

## 8. Key conclusions

1. **KG contributes useful diagnostic signal.** Four of six models improved with KG, and the best KG-augmented systems substantially outperformed every model-only baseline.
2. **Qwen3-4B and Qwen3.5-4B are the strongest current base-model integration candidates.** Their KG-augmented scores were nearly tied and both maintained full schema compliance.
3. **KG context is not automatically beneficial.** Qwen2.5-1.5B and Llama-3.2-3B became worse, demonstrating that context formatting and contract-following ability matter.
4. **Behavior calibration is currently inadequate.** The model-based systems overwhelmingly choose `ASK` and almost never identify `ESCALATE` cases.
5. **Retrieval must be fixed before fine-tuning is interpreted.** The fixed five-fact budget, top-1-only evidence concentration, generic three-question output, and mixed identifier namespaces can teach or reward the wrong behavior.

## 9. Threats to validity

- The development benchmark has only 50 cases.
- The composite score combines pipeline behavior, evidence availability, schema compliance, safety rules, latency, and memory.
- Known retrieval ID mismatches depress question and evidence agreement.
- The retrieval implementation is still under revision, so rankings may change after it is corrected.

## 10. Recommended next steps

1. Normalize all question and fact identifiers to the benchmark contract.
2. Rerun the same 13 complete baselines after the retrieval changes.
3. Resume SFT only after retrieval is stable, select checkpoints on a validation set, and reserve a separate held-out test set for the final evaluation.

## 11. Result artifacts

The report was derived from these complete result groups:

- `outputs/eval/kg-only_scenarios_gold_test_20261127T193047Z/`
- `outputs/eval/model-only_<model>_scenarios_gold_test_20261127T201801Z/`
- `outputs/eval/kg+model_<model>_scenarios_gold_test_20261127T200032Z/`

Each directory contains per-case predictions and a `summary.json` with run metadata, hashes, aggregate metrics, behavior confusion data, and score breakdowns.
