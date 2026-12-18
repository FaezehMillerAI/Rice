# System Prompt Version History

The immutable source of truth is `engine/prompt_versions.py`. Existing prompt records must not be edited. Introduce any future wording or output-contract change as a new version, then update the active pointer in `engine/prompting.py`.

| Version | Introduced | SHA-256 | Status | Summary |
| --- | --- | --- | --- | --- |
| `v0.1` | 2026-10-23 or earlier | unavailable | Documentation only | An earlier report names this version, but its complete text is not present in reachable Git history. No text has been reconstructed or invented. |
| `v0.2` | 2026-11-16 | `3b72874a46f1f757e02efbcb093f72f601ed4bda7f769e88a8bc3f700fc6bf42` | Archived | First shared SFT and evaluation prompt. |
| `v0.3` | 2026-11-25 | `3b72874a46f1f757e02efbcb093f72f601ed4bda7f769e88a8bc3f700fc6bf42` | Archived and replayable | The rendered text remained identical to `v0.2`; response-field ownership moved to `contracts.response`, and retrieved context gained an explicit wire adapter. |
| `v0.4` | 2026-12-01 | `b6c857856f33ba6f9d8c71a1ee1abd7123742b3c33e78f477f769fe02390654a` | Archived and replayable | Adds a concise ordered `ESCALATE`/`ANSWER`/`ASK` policy with a shared ANSWER/ASK boundary. |
| `v0.5` | 2026-12-03 | `6aab35f4e5adc9a51c0eeb2fe5a70599c86194f87684824acca88121439dd6e9` | Experimental and replayable | Clarifies that retrieved candidates are hypotheses, facts are background knowledge, and suggested questions are optional; retains an explicit ordered decision policy. |
| `v0.5.0` | 2026-12-07 | `6aab35f4e5adc9a51c0eeb2fe5a70599c86194f87684824acca88121439dd6e9` | Active | Promotes the exact v0.5 text as the shared default for training and inference. |
| `v0.5.1` | 2026-12-03 | `6c31dde74a1a719efdd2e9ee0f74f6c36bf5cbc562bb02b3dec3ac12f8ad343e` | Experimental and replayable | Removes the explicit order, numbering, and `Otherwise` fallbacks from v0.5 while preserving its three decision criteria. |

## Why v0.4 Was Introduced

Prompt `v0.3` asked for a cautious response and told the model to ask when uncertain, but it did not define when a provisional assessment was appropriate or when escalation took priority. In the six-model baseline, 255 of 264 valid `model-only` outputs selected `ASK`, although the paired development-reference labels contained 117 `ANSWER` and 42 `ESCALATE` cases.

Prompt `v0.4` applies the following decision order:

1. `escalation_required` when the available information calls for urgent safety or expert intervention.
2. `provisional_assessment` when a leading cause is sufficiently supported and no key unanswered observation would materially change the assessment.
3. `needs_more_information` otherwise, with a request for the key missing observation.

The prompt intentionally avoids retriever-specific field instructions and mode-specific safeguards. Both model modes use the same decision policy and output contract; model-only supplies only the public case, while kg+model additionally supplies retrieved evidence.

In a same-set prompt-calibration check on `data/eval/dev_benchmark.json`—not an independent test set—Qwen3-4B used deterministic decoding and otherwise unchanged model settings. Prompt `v0.3` produced 48 `ASK`, 2 `ANSWER`, and 0 `ESCALATE` responses with 22/50 correct behaviors. An earlier v0.4 draft produced 15 `ASK`, 32 `ANSWER`, and 3 `ESCALATE` responses with 34/50 correct behaviors. The current concise policy, with SHA-256 `b6c857856f33ba6f9d8c71a1ee1abd7123742b3c33e78f477f769fe02390654a`, produced 20 `ASK`, 28 `ANSWER`, and 2 `ESCALATE` responses with 39/50 correct behaviors. It improved overall behavior accuracy and matched the development-reference `ASK` support of 20, but it over-predicted `ANSWER` relative to its support of 22 and still under-predicted the eight reference `ESCALATE` cases. These same-set results do not replace a complete evaluation on an independent held-out test set.

## Experimental v0.5 Variants

Prompt `v0.5` keeps the ordered decision hierarchy while making the role of retrieved context explicit. Prompt `v0.5.1` is a minimal ablation that removes the explicit if/elif-style order and fallback wording. On the 50-case development benchmark with full KG context, v0.5.1 improved Qwen3-4B status accuracy from 68% to 72% but reduced Qwen3.5-4B from 70% to 62%; both models predicted more `ASK`. The mixed result does not support replacing v0.5 with v0.5.1. Full settings, per-class metrics, and artifacts are recorded in `docs/12_03_26 KG Prompt Ablation Experiment-Fei.md`.

The `v0.5` text is now active under the formal release identifier `v0.5.0`. The `v0.5.1` ablation remains experimental and does not change training or inference unless selected explicitly.

## Replaying and Comparing Versions

The current prompt is used by default. Evaluation can explicitly select any complete recorded version:

```bash
uv run --locked python -u -m eval.evaluate_unified \
  --modes model-only \
  --model qwen3-4b \
  --prompt-version v0.5.0
```

To replay the previous system-prompt condition, change only the final option to `--prompt-version v0.4`. Each evaluation `run_config.json` records both `system_prompt_version` and `system_prompt_sha256`. Existing adapters should use the version recorded during training to match their original prompt condition. Reproducing a complete historical run additionally requires its recorded Git revision, dataset, retriever and evaluator versions, model revision, and runtime arguments.

Python callers can request an exact historical prompt without changing the default:

```python
messages = build_prompt(public_case, prompt_version="v0.3")
```

SFT and field deployment use the active version and record its version and SHA-256 in their run or inference metadata. Historical experiment reports continue to state the prompt version used at the time and must not be rewritten to `v0.5.0`.
