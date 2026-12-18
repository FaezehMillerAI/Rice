#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

models=("qwen3-4b" "qwen3.5-4b")
adapters=(
  "${QWEN3_ADAPTER:-outputs/sft/sweeps/qwen4b_epoch_lr_grid_bf16/qwen3-4b/ep1_lr1e-4_seed42_r8}"
  "${QWEN35_ADAPTER:-outputs/sft/sweeps/qwen4b_epoch_lr_grid_bf16/qwen3.5-4b/ep1_lr1e-4_seed42_r8}"
)

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
output_root="${OUTPUT_ROOT:-outputs/eval/qwen4b_bf16_tuned_dev_benchmark_${timestamp}}"
failed_runs=()

for index in "${!models[@]}"; do
  model="${models[$index]}"
  adapter="${adapters[$index]}"
  output_dir="$output_root/$model"

  if [[ ! -f "$adapter/adapter_config.json" ]]; then
    echo "Missing adapter_config.json: $adapter" >&2
    exit 2
  fi

  echo
  echo "Evaluating tuned $model"
  echo "Adapter: $adapter"
  echo "Output:  $output_dir"

  if uv run --locked python -u -m eval.evaluate_unified \
    --modes model-only kg+model \
    --model "$model" \
    --adapter "$adapter" \
    --device cuda \
    --dtype bfloat16 \
    --prompt-version v0.5.0 \
    --score-config configs/eval/eval_config.yaml \
    --output-dir "$output_dir" \
    "$@"; then
    echo "Completed: $model"
  else
    status=$?
    failed_runs+=("$model:$status")
    echo "Failed: $model (exit $status)" >&2
  fi
done

if ((${#failed_runs[@]})); then
  echo "Evaluation completed with failures: ${failed_runs[*]}" >&2
  exit 1
fi

echo
echo "Both tuned-model evaluations completed."
echo "Results: $output_root"
