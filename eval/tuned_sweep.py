"""Evaluate every completed adapter from an SFT sweep in two tuned modes."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
from typing import Any, Callable

from sft.sweep import SweepPlan, Trial, build_plan
from sft.trainer import PROJECT_ROOT, resolve_path


EVALUATOR_MODES = ("model-only", "kg+model")
METHOD_LABELS = {
    "model-only": "tuned-model",
    "kg+model": "kg+tuned-model",
}
COMPLETION_FILENAME = "COMPLETED.json"
BATCH_PLAN_FILENAME = "batch_plan.json"
SUMMARY_METRICS = (
    "behavior_correctness",
    "differential_f1",
    "groundedness",
    "schema_compliance",
    "latency_s",
    "predictor_memory_mib",
)
FORBIDDEN_EVALUATOR_OPTIONS = {
    "--adapter", "--backend", "--config", "--dataset", "--load-in-4bit",
    "--model", "--modes", "--output-dir", "--score-config",
}


@dataclass(frozen=True)
class EvaluationJob:
    trial: Trial
    adapter_dir: Path
    output_dir: Path
    fingerprint: str


class EvaluationInterrupted(Exception):
    """Raised after the active evaluator is stopped by an external signal."""

    def __init__(self, signum: int):
        self.signum = signum
        super().__init__(f"evaluation interrupted by signal {signum}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object: {path}")
    return value


def _sha256(paths: list[Path], extra: bytes = b"") -> str:
    digest = hashlib.sha256(extra)
    for path in sorted(paths, key=lambda item: str(item)):
        digest.update(str(path).encode())
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _evaluation_code_paths() -> list[Path]:
    paths = sorted((PROJECT_ROOT / "eval").glob("*.py"))
    paths.extend([
        PROJECT_ROOT / "engine/catalog.py",
        PROJECT_ROOT / "engine/diagnostic_engine.py",
        PROJECT_ROOT / "engine/prompting.py",
        PROJECT_ROOT / "engine/prompt_versions.py",
        PROJECT_ROOT / "engine/retriever.py",
        PROJECT_ROOT / "contracts/response.py",
        PROJECT_ROOT / "contracts/retrieval.py",
    ])
    return [path for path in paths if path.is_file()]


def _evaluation_data_paths(score_config: Path) -> list[Path]:
    import yaml

    config = yaml.safe_load(score_config.read_text(encoding="utf-8-sig"))
    benchmark = config.get("benchmark") if isinstance(config, dict) else None
    benchmark_file = benchmark.get("benchmark_file") if isinstance(benchmark, dict) else None
    if not isinstance(benchmark_file, str) or not benchmark_file.strip():
        raise ValueError(
            f"Evaluation score config must define benchmark.benchmark_file: {score_config}"
        )
    paths = [
        score_config,
        resolve_path(benchmark_file),
        *sorted((PROJECT_ROOT / "registry").glob("*.csv")),
    ]
    paths.extend(
        path
        for path in (
            PROJECT_ROOT / "data/scenarios/richard_facts_842.json",
            PROJECT_ROOT / "data/scenarios/richard_facts_839.json",
        )
        if path.is_file()
    )
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise ValueError(
            "Evaluation input file(s) are missing: "
            + ", ".join(str(path) for path in missing)
        )
    return paths


def _adapter_runtime_paths(adapter: Path, marker: Path) -> list[Path]:
    paths = [
        adapter / "adapter_config.json",
        *sorted(adapter.glob("adapter_model.*")),
        adapter / "run_config.json",
        marker,
    ]
    for directory in (adapter, adapter.parent):
        if not (directory / "tokenizer_config.json").is_file():
            continue
        for pattern in (
            "tokenizer*", "chat_template*", "special_tokens_map.json",
            "added_tokens.json", "vocab.*", "merges.txt", "sentencepiece*",
        ):
            paths.extend(path for path in directory.glob(pattern) if path.is_file())
        break
    return sorted(set(paths), key=str)


def _training_completion_errors(plan: SweepPlan, trial: Trial) -> list[str]:
    adapter = trial.output_dir
    marker = adapter / plan.completion_marker
    errors = []
    if not marker.is_file():
        return [f"missing matching training marker: {marker}"]
    try:
        record = _json(marker)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        return [f"invalid training marker {marker}: {error}"]
    if record.get("sweep") != plan.name:
        errors.append(f"training marker has unexpected sweep: {marker}")
    if record.get("fingerprint") != plan.fingerprint:
        errors.append(f"training marker fingerprint does not match the current sweep: {marker}")
    if record.get("trial") != trial.parameters():
        errors.append(f"training marker trial does not match the expected adapter: {marker}")
    for name in ("adapter_config.json", "run_config.json"):
        path = adapter / name
        if not path.is_file() or path.stat().st_size == 0:
            errors.append(f"missing or empty adapter artifact: {path}")
    weights = [path for path in adapter.glob("adapter_model.*") if path.is_file() and path.stat().st_size]
    if not weights:
        errors.append(f"missing non-empty adapter_model.* weights: {adapter}")
    return errors


def validate_training_adapters(plan: SweepPlan) -> None:
    failures = [
        message
        for trial in plan.trials
        for message in _training_completion_errors(plan, trial)
    ]
    if failures:
        preview = "\n".join(f"  {message}" for message in failures[:20])
        suffix = f"\n  ... and {len(failures) - 20} more" if len(failures) > 20 else ""
        raise ValueError(
            f"Training sweep is not ready: {len(failures)} validation error(s).\n"
            f"{preview}{suffix}"
        )


def _validate_evaluator_args(arguments: list[str]) -> None:
    for argument in arguments:
        option = argument.split("=", 1)[0]
        if option in FORBIDDEN_EVALUATOR_OPTIONS:
            raise ValueError(
                f"Evaluator option {option} is controlled by the tuned sweep and cannot be overridden"
            )


def build_jobs(
    plan: SweepPlan,
    output_root: Path,
    score_config: Path,
    evaluator_args: list[str],
) -> tuple[EvaluationJob, ...]:
    _validate_evaluator_args(evaluator_args)
    code_paths = _evaluation_code_paths()
    data_paths = _evaluation_data_paths(score_config)
    fingerprint_inputs = {
        "evaluator_args": evaluator_args,
        "evaluator_modes": EVALUATOR_MODES,
        "method_labels": METHOD_LABELS,
    }
    arguments = json.dumps(
        fingerprint_inputs, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
    ).encode()
    jobs = []
    for trial in plan.trials:
        marker = trial.output_dir / plan.completion_marker
        try:
            relative_output = trial.output_dir.relative_to(plan.root_dir)
        except ValueError as error:
            raise ValueError(
                f"Adapter directory is outside the configured sweep root: {trial.output_dir}"
            ) from error
        adapter_files = [
            *_adapter_runtime_paths(trial.output_dir, marker),
            *data_paths,
            *code_paths,
        ]
        fingerprint = _sha256(adapter_files, extra=arguments)
        jobs.append(EvaluationJob(
            trial=trial,
            adapter_dir=trial.output_dir,
            output_dir=output_root / relative_output,
            fingerprint=fingerprint,
        ))
    output_directories = [job.output_dir for job in jobs]
    if len(set(output_directories)) != len(output_directories):
        raise ValueError("Evaluation output mapping produced duplicate report directories")
    return tuple(jobs)


def build_evaluator_command(
    job: EvaluationJob,
    score_config: Path,
    staging_dir: Path,
    evaluator_args: list[str],
) -> list[str]:
    return [
        sys.executable, "-u", "-m", "eval.evaluate_unified",
        "--modes", *EVALUATOR_MODES,
        "--model", job.trial.model,
        "--adapter", str(job.adapter_dir),
        "--score-config", str(score_config),
        "--output-dir", str(staging_dir),
        *evaluator_args,
    ]


def _validate_summary(directory: Path, job: EvaluationJob) -> dict[str, Any]:
    summary_path = directory / "summary.json"
    predictions_path = directory / "predictions.jsonl"
    if not summary_path.is_file() or not predictions_path.is_file():
        raise ValueError(f"Evaluation did not produce summary.json and predictions.jsonl: {directory}")
    summary = _json(summary_path)
    run = summary.get("run")
    results = summary.get("results")
    if not isinstance(run, dict) or not isinstance(results, dict):
        raise ValueError(f"Malformed evaluation summary: {summary_path}")
    if run.get("modes") != list(EVALUATOR_MODES) or set(results) != set(EVALUATOR_MODES):
        raise ValueError(f"Evaluation summary has unexpected modes: {summary_path}")
    model = run.get("model")
    if not isinstance(model, dict) or model.get("variant") != "tuned":
        raise ValueError(f"Evaluation summary did not record a tuned model: {summary_path}")
    recorded_adapter = model.get("adapter")
    if not isinstance(recorded_adapter, str) or Path(recorded_adapter).resolve() != job.adapter_dir.resolve():
        raise ValueError(f"Evaluation summary records the wrong adapter: {summary_path}")
    benchmark = run.get("benchmark")
    evaluated_cases = benchmark.get("evaluated_cases") if isinstance(benchmark, dict) else None
    if isinstance(evaluated_cases, bool) or not isinstance(evaluated_cases, int) or evaluated_cases < 1:
        raise ValueError(f"Evaluation summary has an invalid benchmark case count: {summary_path}")
    counts = []
    for mode in EVALUATOR_MODES:
        result = results[mode]
        if not isinstance(result, dict):
            raise ValueError(f"Evaluation summary has a malformed result for {mode}: {summary_path}")
        counts.append(result.get("n"))
    if any(count != evaluated_cases for count in counts):
        raise ValueError(f"Evaluation summary has invalid case counts: {summary_path}")
    prediction_counts = {mode: 0 for mode in EVALUATOR_MODES}
    for line in predictions_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict) or row.get("mode") not in prediction_counts:
            raise ValueError(f"Predictions contain an unexpected mode: {predictions_path}")
        prediction_counts[row["mode"]] += 1
    if any(prediction_counts[mode] != evaluated_cases for mode in EVALUATOR_MODES):
        raise ValueError(
            f"Prediction mode counts do not match the summary: {directory}"
        )
    return summary


def _completion_record(job: EvaluationJob) -> dict[str, Any]:
    return {
        "version": 1,
        "completed_at": _utc_now(),
        "fingerprint": job.fingerprint,
        "adapter": str(job.adapter_dir),
        "output_dir": str(job.output_dir),
        "methods": METHOD_LABELS,
        "trial": job.trial.parameters(),
    }


def _is_completed(job: EvaluationJob) -> bool:
    marker = job.output_dir / COMPLETION_FILENAME
    try:
        record = _json(marker)
        _validate_summary(job.output_dir, job)
    except (OSError, json.JSONDecodeError, ValueError):
        return False
    return (
        record.get("fingerprint") == job.fingerprint
        and record.get("adapter") == str(job.adapter_dir)
        and record.get("trial") == job.trial.parameters()
    )


def preflight(jobs: tuple[EvaluationJob, ...], *, skip_completed: bool) -> tuple[EvaluationJob, ...]:
    pending, conflicts = [], []
    for job in jobs:
        if not job.output_dir.exists():
            pending.append(job)
        elif skip_completed and _is_completed(job):
            continue
        else:
            conflicts.append(job.output_dir)
    if conflicts:
        rendered = "\n".join(f"  {path}" for path in conflicts)
        raise FileExistsError(
            "Refusing to overwrite existing or mismatched evaluation directories:\n" + rendered
        )
    return tuple(pending)


def _append_manifest(path: Path, event: str, job: EvaluationJob, **details: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "time": _utc_now(), "event": event, "fingerprint": job.fingerprint,
        "trial": job.trial.parameters(), "adapter": str(job.adapter_dir),
        "output_dir": str(job.output_dir), **details,
    }
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _metric(result: dict[str, Any], name: str) -> Any:
    item = result.get("metrics", {}).get(name)
    return item.get("value") if isinstance(item, dict) else None


def _aggregate_rows(jobs: tuple[EvaluationJob, ...]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    rows, pairs = [], []
    for job in jobs:
        if not _is_completed(job):
            continue
        summary = _json(job.output_dir / "summary.json")
        scores = {}
        for mode in EVALUATOR_MODES:
            result = summary["results"][mode]
            scores[mode] = result.get("final_score")
            rows.append({
                "model": job.trial.model,
                "num_train_epochs": job.trial.num_train_epochs,
                "learning_rate": job.trial.learning_rate,
                "seed": job.trial.seed,
                "lora_rank": job.trial.lora_rank,
                "lora_alpha": job.trial.lora_alpha,
                "method": METHOD_LABELS[mode],
                "evaluator_mode": mode,
                "n": result.get("n"),
                "final_score": result.get("final_score"),
                **{name: _metric(result, name) for name in SUMMARY_METRICS},
                "inference_errors": result.get("inference_errors"),
                "adapter": str(job.adapter_dir),
                "report_dir": str(job.output_dir),
            })
        left, right = scores["model-only"], scores["kg+model"]
        pairs.append({
            "model": job.trial.model,
            "num_train_epochs": job.trial.num_train_epochs,
            "learning_rate": job.trial.learning_rate,
            "seed": job.trial.seed,
            "lora_rank": job.trial.lora_rank,
            "lora_alpha": job.trial.lora_alpha,
            "tuned_model_score": left,
            "kg_tuned_model_score": right,
            "kg_score_delta": right - left if isinstance(left, (int, float)) and isinstance(right, (int, float)) else None,
            "adapter": str(job.adapter_dir),
            "report_dir": str(job.output_dir),
        })
    return rows, pairs


def _atomic_json(path: Path, value: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _batch_plan(
    jobs: tuple[EvaluationJob, ...], score_config: Path, evaluator_args: list[str],
) -> dict[str, Any]:
    body = {
        "version": 1,
        "score_config": str(score_config),
        "evaluator_modes": list(EVALUATOR_MODES),
        "method_labels": METHOD_LABELS,
        "evaluator_args": evaluator_args,
        "jobs": [
            {
                "fingerprint": job.fingerprint,
                "adapter": str(job.adapter_dir),
                "output_dir": str(job.output_dir),
                "trial": job.trial.parameters(),
            }
            for job in jobs
        ],
    }
    encoded = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return {**body, "fingerprint": hashlib.sha256(encoded).hexdigest()}


def ensure_batch_plan(
    output_root: Path,
    jobs: tuple[EvaluationJob, ...],
    score_config: Path,
    evaluator_args: list[str],
) -> dict[str, Any]:
    expected = _batch_plan(jobs, score_config, evaluator_args)
    path = output_root / BATCH_PLAN_FILENAME
    if path.is_file():
        if _json(path) != expected:
            raise FileExistsError(
                f"Existing evaluation batch plan does not match this run: {path}"
            )
        return expected
    if any(output_root.iterdir()):
        raise FileExistsError(
            f"Existing evaluation root has no matching {BATCH_PLAN_FILENAME}: {output_root}"
        )
    _atomic_json(path, expected)
    return expected


def _atomic_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def write_aggregates(output_root: Path, jobs: tuple[EvaluationJob, ...]) -> None:
    rows, pairs = _aggregate_rows(jobs)
    payload = {
        "updated_at": _utc_now(),
        "expected_adapters": len(jobs),
        "completed_adapters": len(pairs),
        "expected_method_results": len(jobs) * len(EVALUATOR_MODES),
        "completed_method_results": len(rows),
        "method_labels": METHOD_LABELS,
        "results": rows,
    }
    _atomic_json(output_root / "aggregate_summary.json", payload)
    row_fields = [
        "model", "num_train_epochs", "learning_rate", "seed", "lora_rank", "lora_alpha",
        "method", "evaluator_mode", "n", "final_score", *SUMMARY_METRICS,
        "inference_errors", "adapter", "report_dir",
    ]
    pair_fields = [
        "model", "num_train_epochs", "learning_rate", "seed", "lora_rank", "lora_alpha",
        "tuned_model_score", "kg_tuned_model_score", "kg_score_delta", "adapter", "report_dir",
    ]
    _atomic_csv(output_root / "aggregate_summary.csv", rows, row_fields)
    _atomic_csv(output_root / "paired_comparison.csv", pairs, pair_fields)


def run_job(
    job: EvaluationJob,
    score_config: Path,
    evaluator_args: list[str],
) -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    staging = job.output_dir.with_name(f"{job.output_dir.name}.incomplete-{stamp}-{os.getpid()}")
    log_path = staging.parent / f"{staging.name}.log"
    staging.parent.mkdir(parents=True, exist_ok=True)
    command = build_evaluator_command(job, score_config, staging, evaluator_args)
    process = subprocess.Popen(
        command, cwd=PROJECT_ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, bufsize=1, start_new_session=True,
    )
    assert process.stdout is not None
    previous_handlers: dict[int, Any] = {}

    def stop_child(signum: int) -> None:
        if process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            return
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            process.wait()

    def forward_signal(signum: int, _frame: Any) -> None:
        stop_child(signum)
        raise EvaluationInterrupted(signum)

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.signal(signum, forward_signal)
    interruption = None
    try:
        with log_path.open("w", encoding="utf-8") as log:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
    except KeyboardInterrupt:
        stop_child(signal.SIGINT)
        interruption = EvaluationInterrupted(signal.SIGINT)
    except EvaluationInterrupted as error:
        interruption = error
    finally:
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
        process.stdout.close()
    if interruption is not None:
        staging.mkdir(parents=True, exist_ok=True)
        if log_path.is_file():
            os.replace(log_path, staging / "trial.log")
        raise interruption
    status = process.wait()
    staging.mkdir(parents=True, exist_ok=True)
    if log_path.is_file():
        os.replace(log_path, staging / "trial.log")
    if status != 0:
        return status
    _validate_summary(staging, job)
    (staging / COMPLETION_FILENAME).write_text(
        json.dumps(_completion_record(job), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(staging, job.output_dir)
    return 0


def execute(
    jobs: tuple[EvaluationJob, ...],
    *,
    output_root: Path,
    score_config: Path,
    evaluator_args: list[str],
    skip_completed: bool,
    fail_fast: bool,
    lock_file: Path,
    job_runner: Callable[[EvaluationJob, Path, list[str]], int] = run_job,
) -> int:
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    with lock_file.open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Another tuned evaluation queue holds the lock: {lock_file}", file=sys.stderr)
            return 2
        pending = preflight(jobs, skip_completed=skip_completed)
        output_root.mkdir(parents=True, exist_ok=True)
        ensure_batch_plan(output_root, jobs, score_config, evaluator_args)
        manifest = output_root / "manifest.jsonl"
        write_aggregates(output_root, jobs)
        print(
            f"Tuned evaluation sweep: adapters={len(jobs)} pending={len(pending)} "
            f"method_results={len(jobs) * len(EVALUATOR_MODES)}"
        )
        failures = []
        for index, job in enumerate(pending, start=1):
            print(
                f"[{index}/{len(pending)}] START model={job.trial.model} "
                f"epochs={job.trial.num_train_epochs} adapter={job.adapter_dir}"
            )
            _append_manifest(manifest, "started", job)
            failure_error = None
            try:
                status = job_runner(job, score_config, evaluator_args)
            except EvaluationInterrupted as error:
                _append_manifest(manifest, "interrupted", job, signal=error.signum)
                raise
            except (OSError, ValueError, subprocess.SubprocessError) as error:
                status = 1
                failure_error = f"{type(error).__name__}: {error}"
            if status == 0:
                _append_manifest(manifest, "succeeded", job, exit_code=0)
                write_aggregates(output_root, jobs)
                print(f"[{index}/{len(pending)}] DONE report={job.output_dir}")
            else:
                failures.append((job, status))
                details = {"exit_code": status}
                if failure_error is not None:
                    details["error"] = failure_error
                _append_manifest(manifest, "failed", job, **details)
                print(f"[{index}/{len(pending)}] FAILED exit={status} adapter={job.adapter_dir}", file=sys.stderr)
                if fail_fast:
                    break
        if failures:
            print(f"Tuned evaluation finished with {len(failures)} failed adapter(s).", file=sys.stderr)
            return 1
        print(f"Tuned evaluation finished successfully: {len(pending)} adapter(s) evaluated.")
        return 0


def parse_args(argv: list[str] | None = None) -> tuple[argparse.Namespace, list[str]]:
    values = list(sys.argv[1:] if argv is None else argv)
    if "--" in values:
        separator = values.index("--")
        values, evaluator_args = values[:separator], values[separator + 1:]
    else:
        evaluator_args = []
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sweep-config", default="configs/sft/sweeps/epoch_grid_lr5e-4.yaml")
    parser.add_argument("--score-config", default="configs/eval/eval_config.yaml")
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--lock-file", default="outputs/eval/.tuned_sweep_queue.lock")
    parser.add_argument("--skip-completed", action="store_true")
    parser.add_argument("--fail-fast", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(values)
    _validate_evaluator_args(evaluator_args)
    return args, evaluator_args


def main(argv: list[str] | None = None) -> int:
    try:
        args, evaluator_args = parse_args(argv)
        plan = build_plan(args.sweep_config)
        validate_training_adapters(plan)
        score_config = resolve_path(args.score_config)
        output_root = resolve_path(args.output_root)
        jobs = build_jobs(plan, output_root, score_config, evaluator_args)
        if args.dry_run:
            print(
                f"Tuned evaluation dry run: {len(jobs)} adapters, "
                f"{len(jobs) * len(EVALUATOR_MODES)} method results"
            )
            print("Methods: model-only + adapter = tuned-model; kg+model + adapter = kg+tuned-model")
            for index, job in enumerate(jobs, start=1):
                print(f"{index:03d} {job.adapter_dir} -> {job.output_dir}")
            return 0
        return execute(
            jobs,
            output_root=output_root,
            score_config=score_config,
            evaluator_args=evaluator_args,
            skip_completed=args.skip_completed,
            fail_fast=args.fail_fast,
            lock_file=resolve_path(args.lock_file),
        )
    except EvaluationInterrupted as error:
        print(f"Tuned evaluation stopped by signal {error.signum}.", file=sys.stderr)
        return 128 + error.signum
    except (FileExistsError, OSError, ValueError) as error:
        print(f"Tuned evaluation configuration error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
