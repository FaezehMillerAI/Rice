#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

mode="kg-only"
output_dir="outputs/eval/${mode}_scenarios_gold_test_$(date -u +%Y%m%dT%H%M%SZ)"

echo "Evaluation mode: $mode"
echo "Output directory: $output_dir"

exec uv run --locked python -u -m eval.evaluate_unified \
  --modes "$mode" \
  --score-config configs/eval/eval_config.yaml \
  --output-dir "$output_dir" \
  "$@"
