#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

sweep_config="configs/sft/sweeps/epoch_grid_lr5e-4.yaml"
if (($#)) && [[ "$1" != -* ]]; then
  sweep_config="$1"
  shift
fi

exec uv run --locked python -u -m sft.sweep --config "$sweep_config" "$@"
