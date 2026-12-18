#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mode="model-only"
models=(
  "qwen2.5-1.5b"
  "qwen3-4b"
  "phi4-mini"
  "smollm3-3b"
  "qwen3.5-4b"
  "llama3.2-3b"
)
run_timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
failed_models=()

echo "Evaluation mode: $mode"
echo "Base models: ${models[*]}"
echo "Run timestamp: $run_timestamp"

for model in "${models[@]}"; do
  output_dir="outputs/eval/${mode}_${model}_dev_benchmark_${run_timestamp}"

  echo
  echo "Starting base-model evaluation: $model"
  echo "Output directory: $output_dir"

  if uv run --locked python -u -m eval.evaluate_unified \
    --modes "$mode" \
    --model "$model" \
    --device cuda \
    --dtype bfloat16 \
    --score-config configs/eval/eval_config.yaml \
    --output-dir "$output_dir" \
    "$@"; then
    echo "Completed base-model evaluation: $model"
  else
    exit_code=$?
    failed_models+=("$model:$exit_code")
    echo "Base-model evaluation failed: $model (exit code $exit_code)" >&2
  fi
done

echo
if ((${#failed_models[@]})); then
  echo "Completed with failures: ${failed_models[*]}" >&2
  exit 1
fi

echo "All six base-model evaluations completed successfully."
