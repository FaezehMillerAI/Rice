# Rice diagnosis experiment results

Start with the [17 December experiment index](2026-12-17/README.md) and the [18 December evaluation report](../docs/12_18_26%20Model%20Fine-tuning%20and%20Evaluation.md).

| Date in 2026 | Experiments |
| --- | --- |
| 27–28 November | [Earlier baselines and small-sample tests](eval/) in their original directories |
| 1 December | [Prompt v0.4 and decision threshold calibration](history/2026-12-01/) |
| 3 December | [Prompt ablation](history/2026-12-03/) |
| 7 December | [Base and fine-tuned model comparisons](history/2026-12-07/) |
| 8 December | [Knowledge graph, prompt and retrieval ablations](history/2026-12-08/) |
| 17 December | [Steps 00–07 and training records](2026-12-17/) |

## Local files

Relative links under `eval/` keep older scripts and documents working in the original workspace. Archived run configurations retain their original paths. Git tracks the sweep results and configuration files under `sft/sweeps/`. Model weights and checkpoints remain local.

The local `history/` directory also contains a compressed backup of failed loads, incomplete runs and smoke tests from 7–8 December. See `history/recovery.txt` in the original workspace for restoration instructions.
