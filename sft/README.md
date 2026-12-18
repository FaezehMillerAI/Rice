# SFT

Train a BF16 LoRA adapter from the original scenarios with a shared YAML configuration and a model short name. Retrieval runs once per scenario during data preparation; prepared prompts and completions are reused during training.

## Configuration

`configs/sft/training_config.yaml` contains all model choices, data paths, quantization, LoRA, training, logging, and output settings. It is the default for the trainer.

| Short name | Hugging Face model |
| --- | --- |
| `qwen2.5-1.5b` | `Qwen/Qwen2.5-1.5B-Instruct` |
| `qwen3-4b` | `Qwen/Qwen3-4B-Instruct-2507` |
| `phi4-mini` | `microsoft/Phi-4-mini-instruct` |
| `smollm3-3b` | `HuggingFaceTB/SmolLM3-3B` |
| `qwen3.5-4b` | `Qwen/Qwen3.5-4B` |
| `llama3.2-3b` | `meta-llama/Llama-3.2-3B-Instruct` |

Omit `--model` to use `model: qwen2.5-1.5b` from the YAML. The trainer's `--help` lists the current model short names from the default YAML's `models` keys. Each `models` entry holds its full `id`, LoRA `target_modules`, and any `chat_template_kwargs`; the remaining settings are shared. Phi uses fused `qkv_proj`; Qwen3.5 also targets `in_proj_qkv`. SmolLM3 and Qwen3.5 disable thinking in their chat templates. Model loading uses `trust_remote_code=False`.

The defaults use the AI-drafted track from `data/scenarios/workbook_scenarios_v0.2.jsonl`: `data/sft/scenarios_train.json` contains 40 cases and `data/sft/scenarios_val.json` contains 10 cases. The complete 50-case AI pool is retained as `data/sft/scenarios_ai_train_val.json`. Related scenarios with the same `family_id` stay in one split. Human-authored records are reserved for the development benchmark at `data/eval/dev_benchmark.json`; the archived `data/eval/scenarios_gold_test.json` snapshot is not regenerated. The default training settings are 3 epochs, learning rate `1e-4`, LoRA rank 16, and BF16 LoRA without 4-bit quantization. Training fails explicitly unless CUDA BF16 is available, so it cannot silently fall back to FP16, FP32, or QLoRA. The configured `training.max_seq_length` is 3072 tokens for the complete prompt, target answer, and chat-template markers. Longer examples cause an explicit error before model loading, rather than truncating the prompt or assistant labels. Dry runs do not check token lengths.

When the source workbook is available, regenerate the JSONL and all four SFT/evaluation JSON files with `uv run --locked python scripts/process_scenarios_workbook.py`. Their records use schema version `0.2.0`. Historical SFT datasets remain available under `data/sft/` but are not selected by the default configuration.

```yaml
output:
  root_dir: outputs/sft
  experiment_name: '{model}_ep{num_train_epochs}_lr{learning_rate}_seed{seed}_r{lora_rank}'
  sample_preview_filename: sample_preview.json
  run_config_filename: run_config.json
  log_filename: train.log
  pid_filename: train.pid
```

Experiment-name templates support `{model}`, `{lora_rank}`, `{lora_alpha}`, and all fields in `training`, although the supplied template intentionally omits alpha because the sweep always derives it as `2 × rank`. `{model}` uses the selected short name; `{num_train_epochs}`, `{learning_rate}`, and `{seed}` read their values from `training`, while the LoRA fields read from `lora`. In experiment names, `learning_rate` uses compact scientific notation, such as `0.0001` → `1e-4` or `0.00025` → `2.5e-4`; the numeric training value is unchanged. When writing scientific notation as a YAML numeric value for PyYAML, use a form such as `1.0e-4`. Without `--output-dir`, training artifacts are saved under the YAML's `root_dir/experiment_name`, such as `outputs/sft/qwen3-4b_bf16_lora_ep3_lr1e-4_seed42_r16/`. Change the YAML template to `'{model}_baseline'` or use a fixed custom name to change this default. `--output-dir` directly overrides the complete output directory: relative paths are resolved from the project root, and absolute paths are used directly. No experiment name is appended to that override. There are no automatic hashes or rerun suffixes; the same path reuses the same directory. Artifact filename templates support only `{model}` and `{name}`, where `{name}` is the resolved experiment name. The sample preview and resolved configuration are saved during dry runs and training; set `sample_preview_filename: null` or `run_config_filename: null` to disable either file. `sample_preview.json` contains a summary and one processed prompt/completion sample from each of the training and validation splits. Actual training also saves the adapter, tokenizer, metrics, and checkpoints.

## Running

Run from the repository root, which contains both `sft/` and the shared `engine/` package. Use `--config` to select another shared YAML.

```bash
uv run python -m sft.trainer --model qwen3-4b --dry-run
uv run python -m sft.trainer --model qwen3-4b
uv run python -m sft.trainer --model phi4-mini --output-dir outputs/sft/phi4-mini_baseline
```

`--dry-run` prepares the data and prompt/completion examples and saves the configured sample preview without loading a tokenizer or model weights. Training loads the tokenizer and model with Hugging Face's default `from_pretrained` behavior: cached files are reused, and missing files are downloaded. The default-model command is `uv run python -m sft.trainer`.

Use `--background` to launch an independent worker that continues after SSH disconnects while the server remains running. The worker uses the `engine/` package in the same repository checkout. The configured `log_filename` and `pid_filename` are saved inside the actual output directory and support `{model}` and `{name}` templates. Each background launch appends combined stdout/stderr to the log, records its startup PID, and saves the PID file. Foreground runs do not automatically write this log. `--background --dry-run` can check preparation without loading a tokenizer or weights.

```bash
uv run python -m sft.trainer --model qwen3-4b --output-dir outputs/sft/qwen3_bf16_baseline --background
tail -n 100 -f outputs/sft/qwen3_bf16_baseline/train.log
```

Startup displays the worker PID, a command to follow its log, and a stop command containing the actual PID: `kill 12345` on POSIX or `Stop-Process -Id 12345` on Windows, with `12345` replaced by the worker's PID. A displayed PID confirms that the worker was spawned; runtime errors appear in the log. Pressing Ctrl+C stops `tail` only. After reconnecting, the saved PID can be used to stop the worker with `kill "$(cat outputs/sft/qwen3_bf16_baseline/train.pid)"`.

On Windows, follow the log with `Get-Content -LiteralPath 'outputs/sft/qwen3_bf16_baseline/train.log' -Tail 100 -Wait` in PowerShell.

## Matrix Sweeps

Keep one complete single-run configuration in `configs/sft/training_config.yaml`. Put only the experiment search space in `configs/sft/sweeps/*.yaml`, and use `sft/run_sweep.sh` as the common serial queue. This avoids copying the model registry, data paths, quantization settings, and other shared fields into a new training YAML for every learning rate.

The supplied `configs/sft/sweeps/epoch_grid_lr5e-4.yaml` expands to 60 trials: six models, learning rate `5e-4`, epochs 1 through 10, seed 42, and rank 16. Every list under `grid` participates in the Cartesian product. To search more learning rates, seeds, or ranks later, edit those lists instead of changing the script. `lora.alpha_to_rank_ratio: 2` explicitly derives `lora_alpha = 2 × rank`, so alpha is recorded for every trial but does not create another grid dimension.

Validate and inspect all generated paths without training:

```bash
./sft/run_epoch_grid_lr5e-4.sh --dry-run
```

Start the complete serial queue in the background with one command:

```bash
./sft/run_epoch_grid_lr5e-4.sh
```

For the focused Qwen 4B search (Qwen3-4B and Qwen3.5-4B; epochs 1, 2, and 3;
learning rates `1e-4`, `5e-4`, and `1e-3`; LoRA ranks 8, 16, and 32), inspect
and then start the 54-trial
serial queue with:

```bash
./sft/run_qwen4b_epoch_lr_grid.sh --dry-run
./sft/run_qwen4b_epoch_lr_grid.sh
```

This sweep uses `configs/sft/training_config_qwen4b_sweep.yaml`, where
`eval_steps=save_steps=5`. With the current 40-example training split, batch
size 1, and gradient accumulation 8, this evaluates and saves once per epoch.
For every hyperparameter combination, the adapter published at the trial root
is restored from the checkpoint with the lowest validation `eval_loss` seen
within that trial. The grid fixes seed 42 and derives LoRA alpha as `2 × rank`,
giving rank/alpha pairs 8/16, 16/32, and 32/64.

The launcher prints the PID, log path, follow command, and stop command. To
restart after an interruption while retaining verified completed trials, rerun
the same launcher with `--skip-completed`, for example
`./sft/run_qwen4b_epoch_lr_grid.sh --skip-completed`.

All matrix sweeps launched by this runner share one queue lock. At queue start it freezes the matrix, base training YAML, and train/validation datasets under the sweep output directory, and every trainer child reads those same snapshots even if the working copy changes later. The runner starts only one trainer child at a time, forwards stop signals to the active child before releasing the lock, writes a `train.log` in every trial directory, appends state transitions to the sweep's `manifest.jsonl`, and continues after an individual trial failure. It refuses to overwrite existing or incomplete trial directories. A successful trial receives a `COMPLETED.json` tied to the trial parameters and configuration/input fingerprint; after an interrupted queue, add `--skip-completed` to skip only those verified completions. An incomplete directory must be inspected and then explicitly moved or removed before retrying because the trainer does not currently resume from checkpoints.

The trainer always restores the checkpoint with the lowest validation `eval_loss` before publishing the adapter at the experiment root. This policy is fixed in code and cannot be changed by YAML, CLI arguments, background launches, or sweep settings. Consequently, `epN` denotes a run whose maximum training budget is N epochs; its published root adapter may come from an earlier evaluated checkpoint. With the default cosine scheduler, separate epoch-count trials also have different total scheduler lengths, so this grid compares complete training configurations rather than checkpoints from one common 10-epoch learning curve. The number of trials grows multiplicatively, so a practical sequence is to search epoch and learning rate first, repeat the best candidates over several seeds, and then search LoRA rank.

## Plotting Training Loss

Plot a run's recorded loss after training:

```bash
uv run python -m sft.plot_training_loss --run-dir outputs/sft/qwen2.5-1.5b_bf16_lora_ep3_lr1e-4_seed42_r16
```

The standalone command saves `training_loss.png` inside the exact supplied experiment directory. Its title automatically combines the model name and experiment directory name.

## Inputs, Retrieval, and Labels

The prompt contains a system message and a user message. The public case contains `input`, `language`, and `region_id`; `input` selects only `user_text`, `growth_stage_id`, `production_system_id`, and `cultivar_id`. `annotations` are excluded from the prompt and labels. The `natural_response` field has been removed from the actual datasets. Data preparation builds examples without schema, expert-constraint, or split-isolation validation.

SFT imports `engine.KGRetriever` from the same repository checkout, which also supplies the registries and provenance facts. `build_examples(scenarios)` creates a retriever and calls `retrieve(public_case)` directly. This method returns the nine-field `RetrievedContext` passed into the SLM prompt.

The trainer uses one retriever instance for both training and validation data and prints its version at startup. The foreground, background, and preview summaries include `retrieval_version` and `retrieval_revision`. The trainer records these as `retrieval.version` and `retrieval.git_revision` in `run_config.json`, including dry runs. The revision is the Git `HEAD` of the checkout that supplied the retriever, or `null` if Git cannot resolve it.

`SYSTEM_PROMPT_VERSION` in this checkout's `engine/prompting.py` identifies the active shared SFT and inference system prompt, currently `v0.5.0`. Exact expanded historical records are retained in `engine/prompt_versions.py`; existing records are immutable, and a prompt change must add a new version. Startup prints `System prompt version: v0.5.0`; foreground and background summaries include `system_prompt_version` and `system_prompt_sha256`. Dry runs and training save both values in `sample_preview.json` and under `system_prompt` in `run_config.json`. See the prompt-version history in `docs/` for replay instructions. The version is run metadata and is not inserted into the model's prompt text or output JSON.

The current 40/10 SFT targets contain grounding IDs that are not all present in each example's retrieved `evidence_fact_ids`. This is a supervision-versus-context mismatch in the existing data, independent of the system-prompt version. Align the target grounding with the retrieved evidence before treating a new SFT run as a valid grounding experiment.

The shared v0.5.0 prompt is the default for SFT, evaluation, and field inference. Current SFT preparation always calls the retriever and supplies its context, while model-only evaluation omits the retrieval block.

```python
from sft.data_preparation import build_examples
from engine import KGRetriever

examples = build_examples(scenarios, retriever=KGRetriever())
```

The retriever receives only the public case. The shared `TypedDict` types are defined in `engine/retriever.py`: `PublicInput` has `user_text`, `growth_stage_id`, `production_system_id`, and `cultivar_id`, each `str | None`; `PublicCase` has `input: PublicInput`, `language: str | None`, and `region_id: str | None`. Retrieval resolves questions and claim text from the registries, preserves observation states, and includes rule evidence only when its truth-state condition matches the case. Callers use the returned context directly without an intermediate raw-response conversion.

`RetrievedContext` defines the KG-to-SLM interface:

| Field | Type | Content |
| --- | --- | --- |
| `normalized_observations` | `list[Any]` | Observations mapped to canonical KG concepts |
| `candidate_causes` | `list[Any]` | Candidate diseases or other causes |
| `supporting_evidence` | `list[Any]` | Evidence supporting candidate causes |
| `contradicting_evidence` | `list[Any]` | Evidence contradicting candidate causes |
| `missing_observations` | `list[Any]` | Observations still needed to distinguish causes |
| `suggested_questions` | `list[Any]` | Suggested clarifying questions |
| `retrieved_facts` | `list[Any]` | Retrieved KG facts |
| `evidence_fact_ids` | `list[str]` | Identifiers of retrieved evidence facts |
| `evidence_source_ids` | `list[str]` | Identifiers of evidence sources |

The first seven fields retain flexible item formats for the KG implementation; the last two contain string IDs. Data preparation passes all nine fields into the prompt and copies them into `metadata.retrieved_context`. The complete user message for an empty context looks like this:

```text
User query:
{"input":{"user_text":"Rice leaves are yellow after heavy rain.","growth_stage_id":null,"production_system_id":null,"cultivar_id":null},"language":"en","region_id":"region:global"}

retrieved context:
{"normalized_observations":[],"candidate_causes":[],"supporting_evidence":[],"contradicting_evidence":[],"missing_observations":[],"suggested_questions":[],"retrieved_facts":[],"evidence_fact_ids":[],"evidence_source_ids":[]}
```

The nine retrieval fields are input context. The assistant label is only the compact `target_response` JSON with eight fields: `status`, `observations_needed`, `differential`, `actions`, `escalation_required`, `grounding`, `safety_flags`, and `user_response`. The system prompt requires these eight fields and defines `user_response` as a concise, user-facing explanation consistent with the structured fields. The original `target_response` is serialized with all field values preserved, including `grounding` and `user_response`, regardless of the retrieved context. Empty `evidence_fact_ids` does not filter or clear the training label's grounding IDs. The original scenario is preserved.

Training uses teacher forcing: `input_ids` contains the prompt followed by the reference assistant answer. Prompt positions have `labels=-100`; completion and chat-template ending tokens are supervised. Inference supplies only the prompt and asks the model to generate the answer.

## Files

| File | Purpose |
| --- | --- |
| `engine/retriever.py` | Shared `KGRetriever`, public-case and context types, and nine-field retrieval |
| `engine/prompting.py` | Active version selection, shared public-field selection, and prompt construction |
| `engine/prompt_versions.py` | Immutable expanded prompt history and exact-version replay |
| `data_preparation.py` | Scenario loading and prompt/completion preparation |
| `trainer.py` | Tokenization, label masking, and BF16 LoRA training |
| `sweep.py` | Matrix expansion, path preflight, serial execution, manifests, and completion markers |
| `run_sweep.sh` | Thin `uv` launcher for any sweep YAML |
| `run_epoch_grid_lr5e-4.sh` | One-command background launcher for the supplied 60-trial epoch grid |
| `plot_training_loss.py` | Standalone loss plot for one experiment directory |
| `../configs/sft/training_config.yaml` | Shared configuration for all six models |
| `../configs/sft/sweeps/epoch_grid_lr5e-4.yaml` | Six-model, 1–10 epoch, fixed-`5e-4` experiment matrix |
