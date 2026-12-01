# System Prompt Version History

The immutable source of truth is `engine/prompt_versions.py`. Existing prompt records must not be edited. Introduce any future wording or output-contract change as a new version, then update the active pointer in `engine/prompting.py`.

| Version | Introduced | SHA-256 | Status | Summary |
| --- | --- | --- | --- | --- |
| `v0.1` | 2026-10-23 or earlier | unavailable | Documentation only | An earlier report names this version, but its complete text is not present in reachable Git history. No text has been reconstructed or invented. |
| `v0.2` | 2026-11-16 | `3b72874a46f1f757e02efbcb093f72f601ed4bda7f769e88a8bc3f700fc6bf42` | Archived | First shared SFT and evaluation prompt. |
| `v0.3` | 2026-11-25 | `3b72874a46f1f757e02efbcb093f72f601ed4bda7f769e88a8bc3f700fc6bf42` | Archived and replayable | The rendered text remained identical to `v0.2`; response-field ownership moved to `contracts.response`, and retrieved context gained an explicit wire adapter. |
| `v0.4` | 2026-12-01 | `bcb2bbed114b1317b73486d733b2062c1442364cc5d821d2b65c73712ad12a85` | Active | Adds a concise ordered `ESCALATE`/`ANSWER`/`ASK` policy with a shared ANSWER/ASK boundary. |

## Why v0.4 Was Introduced

Prompt `v0.3` asked for a cautious response and told the model to ask when uncertain, but it did not define when a provisional assessment was appropriate or when escalation took priority. In the six-model baseline, 255 of 264 valid `model-only` outputs selected `ASK`, although the paired gold labels contained 117 `ANSWER` and 42 `ESCALATE` cases.

Prompt `v0.4` applies the following decision order:

1. `escalation_required` when the available information calls for urgent safety or expert intervention.
2. `provisional_assessment` when a leading cause is sufficiently supported and no key unanswered observation would materially change the assessment.
3. `needs_more_information` otherwise, with a request for the key missing observation.

The prompt intentionally avoids retriever-specific field instructions and mode-specific safeguards. Both model modes use the same decision policy and output contract; model-only supplies only the public case, while kg+model additionally supplies retrieved evidence.

In a same-set prompt-calibration check on `data/eval/scenarios_gold_test.json`—not an independent test set—Qwen3-4B used deterministic decoding and otherwise unchanged model settings. Prompt `v0.3` produced 48 `ASK`, 2 `ANSWER`, and 0 `ESCALATE` responses with 22/50 correct behaviors. An earlier v0.4 draft produced 15 `ASK`, 32 `ANSWER`, and 3 `ESCALATE` responses with 34/50 correct behaviors. The current concise policy produced 22 `ASK`, 26 `ANSWER`, and 2 `ESCALATE` responses with 37/50 correct behaviors. It improved overall behavior accuracy and brought `ASK` and `ANSWER` closer to their gold supports of 20 and 22, but it still under-predicted the eight gold `ESCALATE` cases. These same-set results do not replace a complete, independently reported evaluation.

## Replaying and Comparing Versions

The current prompt is used by default. Evaluation can explicitly select any complete recorded version:

```bash
uv run --locked python -u -m eval.evaluate_unified \
  --modes model-only \
  --model qwen3-4b \
  --prompt-version v0.4
```

To replay the previous system-prompt condition, change only the final option to `--prompt-version v0.3`. Each evaluation `run_config.json` records both `system_prompt_version` and `system_prompt_sha256`. Existing adapters trained with `v0.3` should use that option to match their original prompt condition; applying `v0.4` to such an adapter is a prompt-transfer experiment. Reproducing a complete historical run additionally requires its recorded Git revision, dataset, retriever and evaluator versions, model revision, and runtime arguments.

Python callers can request an exact historical prompt without changing the default:

```python
messages = build_prompt(public_case, prompt_version="v0.3")
```

SFT and field deployment use the active version and record its version and SHA-256 in their run or inference metadata. Historical experiment reports continue to state the prompt version used at the time and must not be rewritten to `v0.4`.
