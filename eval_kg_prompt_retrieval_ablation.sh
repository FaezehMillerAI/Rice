#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

if [[ -n "${MODEL_NAMES:-}" ]]; then
  read -r -a models <<< "$MODEL_NAMES"
else
  models=("qwen3-4b" "qwen3.5-4b")
fi
settings=(
  "v04_full|v0.4|full"
  "v04_no_questions|v0.4|no-suggested-questions"
  "v05_all_questions_optional|v0.5.0|all-questions-optional"
  "v05_dynamic_with_safety|v0.5.0|full"
  "v05_dynamic_without_safety|v0.5.0|no-runtime-safety-signals"
)

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
output_root="${OUTPUT_ROOT:-outputs/eval/kg_prompt_retrieval_ablation_${timestamp}}"
mkdir -p "$output_root"

for model in "${models[@]}"; do
  for setting in "${settings[@]}"; do
    IFS='|' read -r name prompt_version context_variant <<< "$setting"
    output_dir="$output_root/$model/$name"

    echo
    echo "Model:           $model"
    echo "Setting:         $name"
    echo "Prompt:          $prompt_version"
    echo "Context variant: $context_variant"
    echo "Output:          $output_dir"

    uv run --locked python -u -m eval.evaluate_unified \
      --modes kg+model \
      --model "$model" \
      --device cuda \
      --dtype bfloat16 \
      --prompt-version "$prompt_version" \
      --kg-context-variant "$context_variant" \
      --score-config configs/eval/eval_config.yaml \
      --output-dir "$output_dir" \
      "$@"
  done
done

echo
echo "All KG prompt/retrieval ablations completed."
echo "Results: $output_root"
