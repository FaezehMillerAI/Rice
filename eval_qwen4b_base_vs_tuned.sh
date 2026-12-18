#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# Replace these two paths after the SFT sweep finishes. Each path must point to
# the trial root that contains adapter_config.json, not to the parent model
# directory. Environment variables can override them without editing this file.
qwen3_adapter="${QWEN3_ADAPTER:-outputs/sft/sweeps/qwen4b_epoch_lr_grid_bf16/qwen3-4b/ep1_lr1e-4_seed42_r8}"
qwen35_adapter="${QWEN35_ADAPTER:-outputs/sft/sweeps/qwen4b_epoch_lr_grid_bf16/qwen3.5-4b/ep1_lr1e-4_seed42_r8}"

models=("qwen3-4b" "qwen3.5-4b")
adapters=("$qwen3_adapter" "$qwen35_adapter")
score_config="configs/eval/eval_config.yaml"
prompt_version="v0.5.0"
run_timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
output_root="${OUTPUT_ROOT:-outputs/eval/qwen4b_base_vs_tuned_dev_benchmark_${run_timestamp}}"

usage() {
  cat <<'EOF'
Usage: ./eval_qwen4b_base_vs_tuned.sh [--qwen3-only | --qwen35-only] [--dry-run] [-- EVALUATOR_OPTIONS]

Compare Qwen3-4B and Qwen3.5-4B base models with their selected SFT adapters.
Every base/tuned configuration is evaluated in both model-only and kg+model
modes. Arguments after -- are passed to all four evaluator invocations.

Adapter paths can be edited near the top of this script or supplied at runtime:
  QWEN3_ADAPTER=outputs/sft/... QWEN35_ADAPTER=outputs/sft/... \
    ./eval_qwen4b_base_vs_tuned.sh

Options:
  --qwen3-only   Evaluate only Qwen3-4B base and tuned configurations.
  --qwen35-only  Evaluate only Qwen3.5-4B base and tuned configurations.
  --dry-run      Print evaluator commands without running models.
  -h, --help     Show this help.
EOF
}

dry_run=false
selected_model="all"
evaluator_options=()
while (($#)); do
  case "$1" in
    --qwen3-only)
      if [[ "$selected_model" != "all" ]]; then
        echo "Select only one model filter." >&2
        exit 2
      fi
      selected_model="qwen3-4b"
      shift
      ;;
    --qwen35-only)
      if [[ "$selected_model" != "all" ]]; then
        echo "Select only one model filter." >&2
        exit 2
      fi
      selected_model="qwen3.5-4b"
      shift
      ;;
    --dry-run)
      dry_run=true
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    --)
      shift
      evaluator_options=("$@")
      break
      ;;
    *)
      echo "Unknown wrapper option: $1 (put evaluator options after --)" >&2
      usage >&2
      exit 2
      ;;
  esac
done

print_command() {
  printf '  '
  printf '%q ' "$@"
  printf '\n'
}

if [[ "$dry_run" == false ]]; then
  for index in "${!models[@]}"; do
    if [[ "$selected_model" != "all" && "${models[$index]}" != "$selected_model" ]]; then
      continue
    fi
    adapter="${adapters[$index]}"
    if [[ ! -d "$adapter" ]]; then
      echo "Adapter directory does not exist for ${models[$index]}: $adapter" >&2
      echo "Select the trial with the lowest validation loss and update its path." >&2
      exit 2
    fi
    if [[ ! -f "$adapter/adapter_config.json" ]]; then
      echo "Missing adapter_config.json for ${models[$index]}: $adapter" >&2
      exit 2
    fi
  done
fi

echo "Prompt version: $prompt_version"
echo "Score config: $score_config"
echo "Modes per configuration: model-only kg+model"
echo "Model selection: $selected_model"
echo "Output root: $output_root"

failed_runs=()
for index in "${!models[@]}"; do
  model="${models[$index]}"
  if [[ "$selected_model" != "all" && "$model" != "$selected_model" ]]; then
    continue
  fi
  adapter="${adapters[$index]}"

  base_output="$output_root/$model/base"
  base_command=(
    uv run --locked python -u -m eval.evaluate_unified
    --modes model-only kg+model
    --model "$model"
    --device cuda
    --dtype bfloat16
    --score-config "$score_config"
    --prompt-version "$prompt_version"
    --output-dir "$base_output"
    "${evaluator_options[@]}"
  )

  tuned_output="$output_root/$model/tuned"
  tuned_command=(
    uv run --locked python -u -m eval.evaluate_unified
    --modes model-only kg+model
    --model "$model"
    --adapter "$adapter"
    --device cuda
    --dtype bfloat16
    --score-config "$score_config"
    --prompt-version "$prompt_version"
    --output-dir "$tuned_output"
    "${evaluator_options[@]}"
  )

  echo
  echo "[$model] Base model"
  print_command "${base_command[@]}"
  if [[ "$dry_run" == false ]]; then
    if "${base_command[@]}"; then
      echo "Completed: $model base"
    else
      status=$?
      failed_runs+=("$model/base:$status")
      echo "Failed: $model base (exit $status)" >&2
    fi
  fi

  echo
  echo "[$model] Tuned model"
  echo "  Adapter: $adapter"
  print_command "${tuned_command[@]}"
  if [[ "$dry_run" == false ]]; then
    if "${tuned_command[@]}"; then
      echo "Completed: $model tuned"
    else
      status=$?
      failed_runs+=("$model/tuned:$status")
      echo "Failed: $model tuned (exit $status)" >&2
    fi
  fi
done

if [[ "$dry_run" == true ]]; then
  echo
  if [[ "$selected_model" == "all" ]]; then
    echo "Dry run complete: 4 evaluator invocations, 8 mode/configuration results."
  else
    echo "Dry run complete: 2 evaluator invocations, 4 mode/configuration results."
  fi
  exit 0
fi

echo
if ((${#failed_runs[@]})); then
  echo "Evaluation completed with failures: ${failed_runs[*]}" >&2
  exit 1
fi

echo "All comparisons completed successfully."
echo "Results: $output_root"
