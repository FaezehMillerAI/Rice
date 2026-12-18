#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/.."

sweep_config="configs/sft/sweeps/qwen4b_epoch_lr_grid.yaml"
log_dir="outputs/sft/logs"
pid_file="$log_dir/qwen4b_epoch_lr_grid_queue.pid"

if [[ "${1:-}" == "--dry-run" ]]; then
  shift
  exec ./sft/run_sweep.sh "$sweep_config" --dry-run "$@"
fi

mkdir -p "$log_dir"

if [[ -f "$pid_file" ]]; then
  existing_pid="$(tr -d '[:space:]' < "$pid_file")"
  if [[ "$existing_pid" =~ ^[1-9][0-9]*$ ]] && kill -0 "$existing_pid" 2>/dev/null; then
    echo "The Qwen 4B epoch/LR sweep is already running with PID $existing_pid." >&2
    exit 2
  fi
fi

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
queue_log="$log_dir/qwen4b_epoch_lr_grid_${timestamp}.log"

nohup setsid ./sft/run_sweep.sh "$sweep_config" "$@" \
  </dev/null >"$queue_log" 2>&1 &
queue_pid=$!
printf '%s\n' "$queue_pid" > "$pid_file"

echo "Started the 54-trial serial Qwen 4B SFT queue."
echo "PID: $queue_pid"
echo "Log: $queue_log"
echo "Follow: tail -f '$queue_log'"
echo "Stop: kill \"\$(cat '$pid_file')\""
