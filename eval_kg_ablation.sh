#!/usr/bin/env bash
# Run one base model on the two distinct prompt inputs. No adapter or training.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
model="${MODEL:-qwen3-4b}"
root="${OUTPUT_ROOT:-outputs/eval/kg_ablation_${model//\//_}_$(date -u +%Y%m%dT%H%M%SZ)}"
for argument in "$@"; do
  case "${argument%%=*}" in
    --dataset|--score-config|--adapter|--top-k-candidates|--top-k-questions|--kg-context-variant|--kg-ablation|--modes|--model|--output-dir|--prompt-version)
      echo "The paired runner manages ${argument%%=*}. Use MODEL or OUTPUT_ROOT for those settings." >&2
      exit 1 ;;
  esac
done
git diff --quiet 2d19f12 -- engine/retriever.py engine/normalizer.py engine/diagnostic_engine.py \
  data/eval/dev_benchmark.json configs/eval/eval_config.yaml eval/scoring.py || {
    echo "Frozen retrieval, benchmark or scoring files differ from 2d19f12." >&2
    exit 1
  }
mkdir -p "$(dirname "$root")"
mkdir "$root"
common=(--prompt-version v0.5
        --dataset data/eval/dev_benchmark.json --score-config configs/eval/eval_config.yaml
        --top-k-candidates 3 --top-k-questions 3 --seed 42)
echo "Output: $root"
uv run --locked python -u -m eval.evaluate_unified "${common[@]}" "$@" \
  --modes kg-only --output-dir "$root/C1"
common+=(--modes kg+model --model "$model")
uv run --locked python -u -m eval.evaluate_unified "${common[@]}" "$@" \
  --output-dir "$root/without_advisory" --kg-ablation C2
uv run --locked python -u -m eval.evaluate_unified "${common[@]}" "$@" \
  --output-dir "$root/with_advisory" --kg-ablation C3 C4 C5
uv run --locked python -m eval.analyze_kg_ablation --root "$root"
