# Rice model bake-off · 18 December 2026

[Read the full report](../../../docs/12_18_26%20KG%20and%20Base%20Model%20Bake-off%20Report-Fei.md) · [Compare all 13 runs](comparison.csv) · [Review output errors](errors.csv)

We compare the deterministic KG with six unmodified base checkpoints, each tested with and without the KG. The November benchmark and today's development file have identical SHA-256 hashes. We reserve the independent gold set for later evaluation.

Run `bash outputs/2026-12-18/bake-off/run.sh` from the repository root with the project virtual environment and cached checkpoints. Completed runs are skipped. Use an empty destination for a fresh comparison. The runner uses local files, greedy decoding, seed 42, BF16 on CUDA and no adapter. Each model runs sequentially on the same 50 cases in both modes. The resource score depends on hardware and machine load.

## Reading the tables

- `comparison.csv` records weighted scores, the subtotal excluding resource efficiency (maximum 95), decision counts, validity, latency and peak memory. November scores use the historical evaluator.
- `unweighted.csv` reports 15 means on a 0–1 scale. `contributions.csv` reports the corresponding weighted points.
- `per_class.csv` gives precision, recall, F1 and counts for each action.
- `paired.csv` measures the gain from adding retrieval to the same model. Fixed and lost count corrections and regressions relative to KG-only.
- `decisions.csv` aligns decisions by case ID. `retrieval.json` evaluates the KG independently.
- Each run directory contains its own configuration, metrics and local raw predictions.

The November and December pipelines differ in prompts, retrieval, registry content and scoring policies. Compare December modes under the common evaluator when estimating the effect of providing KG context.
