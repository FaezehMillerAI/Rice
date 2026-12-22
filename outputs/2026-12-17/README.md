# Experiment index for 17 December 2026

[18 December evaluation report](../../docs/12_18_26%20Model%20Fine-tuning%20and%20Evaluation-Fei.md) · [Training and sweep records](../sft/sweeps/) · [All experiments](../README.md)

We evaluated the models on 50 development cases. The fine-tuning pilot used 40 training cases and 10 validation cases. The baseline used prompt v0.5.0, retrieval v0.3 and retrieval contract v0.4.

| Step | Experiment | Results |
| --- | --- | --- |
| 00 | Environment and versions | [Run manifest](../../docs/step00_20261217/manifest.json) |
| 01 | Knowledge graph (KG) alone and with each base model | [Baselines](step01_20261217_102024/) · [Retrieval metrics](step01_20261217_102024/retrieval.json) |
| 01-B | Model decisions with and without the KG | [Paired cases](step01b_20261217/pairs.csv) |
| 02 | Which KG errors did the models correct? | [Analysis](step02_20261217/report.md) · [Error cases](step02_20261217/errors.csv) |
| 03 | Triage signal ablation | [Analysis](step03_20261217/report.md) · [Metrics](step03_20261217/metrics.csv) |
| 04 | Suggested questions and unnecessary follow-ups | [Analysis](step04_20261217/report.md) · [Metrics](step04_20261217/metrics.csv) |
| 05 | LoRA hyperparameter search and inference | [Report](step05_20261217/report.md) · [18 training runs](step05_20261217/trials.csv) · [Results after screening](step05_20261217/screened/metrics.csv) |
| 05-B | Generation failures, citations and examples of KG error correction | [Analysis](step05b_20261217/report.md) · [Development metrics](step05b_20261217/dev_metrics.csv) |
| 06 | Robustness to retrieval errors | [Analysis](step06_20261217/report.md) · [Full summary](step06_20261217/summary.csv), including R5, which the main report excludes |

## Supplementary experiments

- [01-C Disease name mapping](step01c_20261217/summary.csv) is outside the scope of the main report.
- [07 Safety routing and verification](step07_20261217/report.md) is separate because the additional cases have not undergone expert review.
