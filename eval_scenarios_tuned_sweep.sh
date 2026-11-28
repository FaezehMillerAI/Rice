#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

sweep_config="configs/sft/sweeps/epoch_grid_lr5e-4.yaml"
score_config="configs/eval/eval_config.yaml"
lock_file="outputs/eval/.tuned_sweep_queue.lock"
log_dir="outputs/eval/logs"
pid_file="$log_dir/tuned_sweep_queue.pid"

usage() {
  cat <<'EOF'
Usage: ./eval_scenarios_tuned_sweep.sh [OPTIONS] [-- EVALUATOR_OPTIONS]

Run the 60-adapter tuned evaluation sweep in the background by default.

Wrapper options:
  --resume DIR       Resume an existing output root and skip completed adapters.
  --dry-run          Validate and print the plan in the foreground.
  --skip-completed   Skip matching completed adapter evaluations.
  --fail-fast        Stop the queue after the first failed adapter.
  -h, --help         Show this help in the foreground.

Arguments after -- are passed to eval.evaluate_unified unchanged. The wrapper
controls --sweep-config, --score-config, --output-root, and --lock-file.
EOF
}

is_controlled_option() {
  local option="${1%%=*}"
  local controlled
  for controlled in --sweep-config --score-config --output-root --lock-file; do
    # argparse accepts unambiguous long-option abbreviations, so reject those
    # prefixes as well as the full controlled option.
    if [[ "$controlled" == "$option"* ]]; then
      return 0
    fi
  done
  return 1
}

runner_args=()
evaluator_tail=()
resume_root=""
dry_run=false
show_help=false

while (($#)); do
  argument="$1"
  if [[ "$argument" == "--" ]]; then
    evaluator_tail=("$@")
    break
  fi
  if is_controlled_option "$argument"; then
    echo "This wrapper controls ${argument%%=*}; it cannot be overridden." >&2
    exit 2
  fi
  case "$argument" in
    -h|--help)
      show_help=true
      shift
      ;;
    --dry-run)
      dry_run=true
      shift
      ;;
    --resume)
      if (($# < 2)) || [[ "$2" == --* ]]; then
        echo "--resume requires an existing output directory." >&2
        exit 2
      fi
      if [[ -n "$resume_root" ]]; then
        echo "--resume may only be specified once." >&2
        exit 2
      fi
      resume_root="$2"
      shift 2
      ;;
    --resume=*)
      if [[ -n "$resume_root" ]]; then
        echo "--resume may only be specified once." >&2
        exit 2
      fi
      resume_root="${argument#*=}"
      if [[ -z "$resume_root" ]]; then
        echo "--resume requires an existing output directory." >&2
        exit 2
      fi
      shift
      ;;
    *)
      runner_args+=("$argument")
      shift
      ;;
  esac
done

if [[ "$show_help" == true ]]; then
  usage
  exit 0
fi

if [[ -n "$resume_root" ]]; then
  if [[ ! -d "$resume_root" ]]; then
    echo "Resume output directory does not exist: $resume_root" >&2
    exit 2
  fi
  output_root="$(cd -- "$resume_root" && pwd -P)"
  runner_args+=("--skip-completed")
else
  if [[ "$dry_run" == true ]]; then
    output_root="outputs/eval/tuned-model__kg+tuned-model_scenarios_gold_test_DRY_RUN"
  else
    timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
    output_root="outputs/eval/tuned-model__kg+tuned-model_scenarios_gold_test_${timestamp}"
  fi
fi

command=(
  ./eval/run_tuned_sweep.sh
  --sweep-config "$sweep_config"
  --score-config "$score_config"
  --output-root "$output_root"
  --lock-file "$lock_file"
  "${runner_args[@]}"
)
if [[ "$dry_run" == true ]]; then
  command+=(--dry-run)
fi
command+=("${evaluator_tail[@]}")

if [[ "$dry_run" == true ]]; then
  exec "${command[@]}"
fi

mkdir -p "$log_dir"
if [[ -f "$pid_file" ]]; then
  existing_pid="$(tr -d '[:space:]' < "$pid_file")"
  if [[ "$existing_pid" =~ ^[1-9][0-9]*$ ]] && kill -0 "$existing_pid" 2>/dev/null; then
    echo "The tuned evaluation queue is already running with PID $existing_pid." >&2
    exit 2
  fi
fi

timestamp="$(date -u +%Y%m%dT%H%M%SZ)"
queue_log="$log_dir/tuned_sweep_${timestamp}.log"

nohup setsid "${command[@]}" </dev/null >"$queue_log" 2>&1 &
queue_pid=$!
printf '%s\n' "$queue_pid" >"$pid_file"

echo "Started the serial tuned evaluation queue."
echo "Adapters: 60"
echo "Method results: 120 (tuned-model + kg+tuned-model)"
echo "PID: $queue_pid"
echo "Output: $output_root"
echo "Log: $queue_log"
echo "Follow: tail -f '$queue_log'"
echo "Stop: kill \"\$(cat '$pid_file')\""
