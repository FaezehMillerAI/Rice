# Current Evaluation Metrics Principles

This directory records the current evaluation contract. Historical metric
documents remain unchanged so that earlier experiment reports stay reproducible.

## Version and scope

- Evaluator version: `v0.5.0`
- Weighted metrics: 15
- Metric categories: 13
- Default configured weight sum: `1.00`
- Per-case score range: 0–100

The evaluator measures final response quality, output safety, grounding,
contract compliance, runtime efficiency, and whether required confounders are
retained in the model's output differential.

## Reference principles

Most reference-dependent metrics use the structured fields in
`target_response`. `output_confounder_recall` is the documented exception: it
uses `annotations.required_confounders` to test whether the final SLM output
retains plausible alternatives selected by the benchmark authors.

The metric is intentionally output-facing. Retrieval-only confounder recall is
reported separately by `eval/evaluate_retrieval.py`; it does not establish that
the SLM preserved those alternatives in its final answer.

## Output Confounder Recall

Let `P` be the set of IDs in the complete `prediction.differential`, and let
`C` be the set of IDs in `annotations.required_confounders`.

```text
output_confounder_recall = 1                                      if C is empty
output_confounder_recall = count(P intersect C) / count(C)        otherwise
```

Rules:

- An empty required-confounder label receives full credit (`1.0`), not `N/A`.
- Matching is exact and case-sensitive after set deduplication.
- The complete output differential is evaluated; the first position is not
  excluded.
- Extra candidates do not directly reduce this recall. Differential F1
  separately penalizes unnecessary candidates.
- Ranking quality remains the responsibility of Differential P@1 and R@3.
- Each prediction artifact stores required IDs, hit IDs, counts, and the empty
  reference policy for auditability.

This definition separates two questions: whether a plausible confounder was
retained at all, and whether the primary diagnosis was ranked correctly.

## Default weights

| Metric | Weight |
| --- | ---: |
| Behavior Correctness | 0.20 |
| Differential P@1 | 0.05 |
| Differential R@3 | 0.05 |
| Differential F1 | 0.05 |
| Output Confounder Recall | 0.05 |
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

The former additional 0.05 assigned to Differential F1 is now assigned to
Output Confounder Recall. The three general differential metrics therefore
carry 0.15 in total, while the confounder-retention slice carries 0.05.

## N/A and invalid-output policy

- A numeric metric keeps its configured weight and value.
- A genuinely non-applicable metric receives full effective credit without
  weight redistribution.
- An applicable but unavailable metric receives zero effective credit.
- An invalid normalized prediction is gated to a zero total score.
- Output Confounder Recall is always applicable because its empty-label case is
  explicitly defined as `1.0`.
