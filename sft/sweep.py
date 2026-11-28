"""Expand an SFT experiment matrix and run its trials sequentially."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import fcntl
import hashlib
from itertools import product
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
from typing import Any, Callable

from .trainer import PROJECT_ROOT, format_scientific, resolve_path


@dataclass(frozen=True)
class Trial:
    model: str
    learning_rate: float
    num_train_epochs: int
    seed: int
    lora_rank: int
    lora_alpha: int
    output_dir: Path

    def parameters(self) -> dict[str, Any]:
        values = asdict(self)
        values["output_dir"] = str(self.output_dir)
        return values


@dataclass(frozen=True)
class SweepPlan:
    name: str
    source: Path
    base_config: Path
    source_snapshot: Path
    base_config_snapshot: Path
    train_data_snapshot: Path
    validation_data_snapshot: Path
    trials: tuple[Trial, ...]
    root_dir: Path
    completion_marker: str
    manifest: Path
    trial_log_filename: str
    lock_file: Path
    continue_on_error: bool
    fingerprint: str
    source_contents: bytes = field(repr=False)
    base_config_contents: bytes = field(repr=False)
    train_data_contents: bytes = field(repr=False)
    validation_data_contents: bytes = field(repr=False)


class SweepInterrupted(Exception):
    """Raised after the current trainer is stopped by an external signal."""

    def __init__(self, signum: int):
        self.signum = signum
        super().__init__(f"sweep interrupted by signal {signum}")


def _parse_yaml(contents: bytes, path: Path) -> dict[str, Any]:
    import yaml

    value = yaml.safe_load(contents.decode("utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Sweep config must contain a YAML mapping: {path}")
    return value


def _dump_yaml(value: dict[str, Any]) -> bytes:
    import yaml

    return yaml.safe_dump(value, sort_keys=False, allow_unicode=True).encode("utf-8")


def _nonempty_list(mapping: dict[str, Any], key: str, default: Any = None) -> list[Any]:
    value = mapping.get(key, [default] if default is not None else None)
    if not isinstance(value, list) or not value:
        raise ValueError(f"grid.{key} must be a non-empty YAML list")
    return value


def _positive_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{label} must contain positive integers; got {value!r}")
    return value


def _nonnegative_integer(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{label} must contain non-negative integers; got {value!r}")
    return value


def _positive_number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must contain numbers; got {value!r}")
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{label} must contain finite positive numbers; got {value!r}")
    return parsed


def _reject_unknown_keys(mapping: dict[str, Any], allowed: set[str], label: str) -> None:
    unknown = sorted(set(mapping) - allowed)
    if unknown:
        raise ValueError(f"Unknown {label} key(s): {', '.join(unknown)}")


def build_plan(path: str | Path) -> SweepPlan:
    source = resolve_path(path)
    source_contents = source.read_bytes()
    sweep = _parse_yaml(source_contents, source)
    _reject_unknown_keys(
        sweep,
        {"version", "name", "base_config", "models", "grid", "lora", "output", "execution"},
        "top-level",
    )
    if sweep.get("version") != 1:
        raise ValueError(f"Unsupported sweep version {sweep.get('version')!r}; expected 1")

    name = sweep.get("name")
    if (
        not isinstance(name, str) or not name.strip() or name == ".."
        or Path(name).name != name
    ):
        raise ValueError("name must be one non-empty relative path component")
    base_config_value = sweep.get("base_config")
    if not isinstance(base_config_value, str) or not base_config_value:
        raise ValueError("base_config must be a non-empty path string")
    base_config = resolve_path(base_config_value)
    base_source_contents = base_config.read_bytes()
    base_source = _parse_yaml(base_source_contents, base_config)
    base = base_source

    models = sweep.get("models")
    if not isinstance(models, list) or not models or not all(isinstance(item, str) for item in models):
        raise ValueError("models must be a non-empty list of model short names")
    if len(set(models)) != len(models):
        raise ValueError("models contains duplicate short names")
    unknown_models = sorted(set(models) - set(base["models"]))
    if unknown_models:
        raise ValueError(f"Unknown model short name(s): {', '.join(unknown_models)}")

    grid = sweep.get("grid")
    if not isinstance(grid, dict):
        raise ValueError("grid must be a YAML mapping")
    _reject_unknown_keys(
        grid, {"learning_rate", "num_train_epochs", "seed", "lora_rank"}, "grid",
    )
    learning_rates = [
        _positive_number(value, "grid.learning_rate")
        for value in _nonempty_list(grid, "learning_rate", base["training"]["learning_rate"])
    ]
    epochs = [
        _positive_integer(value, "grid.num_train_epochs")
        for value in _nonempty_list(grid, "num_train_epochs", base["training"]["num_train_epochs"])
    ]
    seeds = [
        _nonnegative_integer(value, "grid.seed")
        for value in _nonempty_list(grid, "seed", base["training"]["seed"])
    ]
    ranks = [
        _positive_integer(value, "grid.lora_rank")
        for value in _nonempty_list(grid, "lora_rank", base["lora"]["r"])
    ]
    lora = sweep.get("lora", {})
    if not isinstance(lora, dict):
        raise ValueError("lora must be a YAML mapping")
    _reject_unknown_keys(lora, {"alpha_to_rank_ratio"}, "lora")
    if "alpha_to_rank_ratio" not in lora:
        raise ValueError("lora.alpha_to_rank_ratio must be specified explicitly")
    alpha_to_rank_ratio = _positive_integer(
        lora.get("alpha_to_rank_ratio", 2), "lora.alpha_to_rank_ratio",
    )

    output = sweep.get("output")
    if not isinstance(output, dict):
        raise ValueError("output must be a YAML mapping")
    _reject_unknown_keys(
        output,
        {
            "root_dir", "directory_template", "completion_marker",
            "manifest_filename", "trial_log_filename",
        },
        "output",
    )
    root_value = output.get("root_dir")
    template = output.get("directory_template")
    if not isinstance(root_value, str) or not root_value:
        raise ValueError("output.root_dir must be a non-empty path string")
    if not isinstance(template, str) or not template:
        raise ValueError("output.directory_template must be a non-empty string")
    root_dir = resolve_path(root_value)

    trials = []
    for model, learning_rate, epoch, seed, rank in product(
        models, learning_rates, epochs, seeds, ranks,
    ):
        alpha = alpha_to_rank_ratio * rank
        values = {
            "name": name,
            "model": model,
            "learning_rate": format_scientific(learning_rate),
            "num_train_epochs": epoch,
            "seed": seed,
            "lora_rank": rank,
            "lora_alpha": alpha,
        }
        try:
            relative_directory = Path(template.format(**values))
        except (KeyError, ValueError) as error:
            raise ValueError(f"Invalid output.directory_template: {error}") from error
        if relative_directory.is_absolute() or ".." in relative_directory.parts:
            raise ValueError("output.directory_template must produce a relative path inside output.root_dir")
        trials.append(Trial(
            model=model, learning_rate=learning_rate, num_train_epochs=epoch,
            seed=seed, lora_rank=rank, lora_alpha=alpha,
            output_dir=root_dir / relative_directory,
        ))

    directories = [trial.output_dir for trial in trials]
    if len(set(directories)) != len(directories):
        raise ValueError(
            "output.directory_template does not uniquely identify every trial; "
            "include all varying hyperparameters"
        )

    execution = sweep.get("execution", {})
    if not isinstance(execution, dict):
        raise ValueError("execution must be a YAML mapping")
    _reject_unknown_keys(execution, {"continue_on_error", "lock_file"}, "execution")
    continue_on_error = execution.get("continue_on_error", True)
    if not isinstance(continue_on_error, bool):
        raise ValueError("execution.continue_on_error must be true or false")
    lock_value = execution.get("lock_file", "outputs/sft/.training_queue.lock")
    if not isinstance(lock_value, str) or not lock_value:
        raise ValueError("execution.lock_file must be a non-empty path string")

    marker = output.get("completion_marker", "COMPLETED.json")
    manifest_filename = output.get("manifest_filename", "manifest.jsonl")
    log_filename = output.get("trial_log_filename", "train.log")
    for label, value in (
        ("completion_marker", marker),
        ("manifest_filename", manifest_filename),
        ("trial_log_filename", log_filename),
    ):
        if (
            not isinstance(value, str) or not value or value == ".."
            or Path(value).name != value
        ):
            raise ValueError(f"output.{label} must be a filename, not a path")

    sweep_root = root_dir / name
    dataset = base_source.get("dataset")
    if not isinstance(dataset, dict):
        raise ValueError("The base config dataset must be a YAML mapping")
    train_data_value = dataset.get("train_data_path")
    validation_data_value = dataset.get("val_data_path")
    if not isinstance(train_data_value, str) or not train_data_value:
        raise ValueError("The base config dataset.train_data_path must be a path string")
    if not isinstance(validation_data_value, str) or not validation_data_value:
        raise ValueError("The base config dataset.val_data_path must be a path string")
    train_data_source = resolve_path(train_data_value)
    validation_data_source = resolve_path(validation_data_value)
    train_data_contents = train_data_source.read_bytes()
    validation_data_contents = validation_data_source.read_bytes()
    train_data_snapshot = sweep_root / "inputs" / "train.json"
    validation_data_snapshot = sweep_root / "inputs" / "validation.json"
    dataset["train_data_path"] = str(train_data_snapshot)
    dataset["val_data_path"] = str(validation_data_snapshot)
    base_config_contents = _dump_yaml(base_source)
    fingerprint = hashlib.sha256(
        source_contents + b"\0" + base_source_contents
        + b"\0" + train_data_contents + b"\0" + validation_data_contents
    ).hexdigest()
    return SweepPlan(
        name=name, source=source, base_config=base_config,
        source_snapshot=sweep_root / "sweep_config.snapshot.yaml",
        base_config_snapshot=sweep_root / "base_config.snapshot.yaml",
        train_data_snapshot=train_data_snapshot,
        validation_data_snapshot=validation_data_snapshot,
        trials=tuple(trials),
        root_dir=sweep_root, completion_marker=marker,
        manifest=sweep_root / manifest_filename, trial_log_filename=log_filename,
        lock_file=resolve_path(lock_value), continue_on_error=continue_on_error,
        fingerprint=fingerprint,
        source_contents=source_contents, base_config_contents=base_config_contents,
        train_data_contents=train_data_contents,
        validation_data_contents=validation_data_contents,
    )


def build_trial_command(plan: SweepPlan, trial: Trial) -> list[str]:
    command = [
        sys.executable, "-u", "-m", "sft.trainer",
        "--config", str(plan.base_config_snapshot),
        "--model", trial.model,
        "--learning-rate", str(trial.learning_rate),
        "--num-train-epochs", str(trial.num_train_epochs),
        "--seed", str(trial.seed),
        "--lora-rank", str(trial.lora_rank),
        "--lora-alpha", str(trial.lora_alpha),
        "--output-dir", str(trial.output_dir),
    ]
    return command


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _append_manifest(plan: SweepPlan, event: str, trial: Trial, **details: Any) -> None:
    plan.manifest.parent.mkdir(parents=True, exist_ok=True)
    record = {
        "time": _utc_now(), "sweep": plan.name, "fingerprint": plan.fingerprint,
        "event": event, "trial": trial.parameters(), **details,
    }
    with plan.manifest.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def _completion_record(plan: SweepPlan, trial: Trial) -> dict[str, Any]:
    return {
        "sweep": plan.name,
        "fingerprint": plan.fingerprint,
        "completed_at": _utc_now(),
        "trial": trial.parameters(),
    }


def _is_matching_completion(plan: SweepPlan, trial: Trial) -> bool:
    marker = trial.output_dir / plan.completion_marker
    if not marker.is_file():
        return False
    try:
        record = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    return (
        record.get("sweep") == plan.name
        and record.get("fingerprint") == plan.fingerprint
        and record.get("trial") == trial.parameters()
    )


def preflight(plan: SweepPlan, *, skip_completed: bool) -> tuple[Trial, ...]:
    pending = []
    conflicts = []
    for trial in plan.trials:
        if not trial.output_dir.exists():
            pending.append(trial)
        elif skip_completed and _is_matching_completion(plan, trial):
            continue
        else:
            conflicts.append(trial.output_dir)
    if conflicts:
        rendered = "\n".join(f"  {path}" for path in conflicts)
        raise FileExistsError(
            "Refusing to reuse existing or incomplete trial output directories:\n" + rendered
        )
    return tuple(pending)


def _ensure_snapshot(path: Path, expected: bytes) -> None:
    if path.exists():
        if not path.is_file() or path.read_bytes() != expected:
            raise FileExistsError(f"Refusing to replace a different sweep snapshot: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(expected)


def prepare_snapshots(plan: SweepPlan) -> None:
    """Freeze the matrix and base config used by every child in this queue."""
    _ensure_snapshot(plan.source_snapshot, plan.source_contents)
    _ensure_snapshot(plan.train_data_snapshot, plan.train_data_contents)
    _ensure_snapshot(plan.validation_data_snapshot, plan.validation_data_contents)
    _ensure_snapshot(plan.base_config_snapshot, plan.base_config_contents)


def run_trial(plan: SweepPlan, trial: Trial) -> int:
    trial.output_dir.mkdir(parents=True, exist_ok=False)
    command = build_trial_command(plan, trial)
    log_path = trial.output_dir / plan.trial_log_filename
    with log_path.open("w", encoding="utf-8") as log:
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
            raise SweepInterrupted(signum)

        for signum in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[signum] = signal.signal(signum, forward_signal)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
        except KeyboardInterrupt:
            stop_child(signal.SIGINT)
            raise SweepInterrupted(signal.SIGINT) from None
        finally:
            for signum, handler in previous_handlers.items():
                signal.signal(signum, handler)
            process.stdout.close()
        return process.wait()


def execute_plan(
    plan: SweepPlan, *, skip_completed: bool = False,
    trial_runner: Callable[[SweepPlan, Trial], int] = run_trial,
) -> int:
    plan.lock_file.parent.mkdir(parents=True, exist_ok=True)
    with plan.lock_file.open("w", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"Another SFT queue holds the lock: {plan.lock_file}", file=sys.stderr)
            return 2

        pending = preflight(plan, skip_completed=skip_completed)
        prepare_snapshots(plan)
        skipped = len(plan.trials) - len(pending)
        print(
            f"Sweep {plan.name}: total={len(plan.trials)} pending={len(pending)} "
            f"completed_skipped={skipped}"
        )
        failures = []
        for index, trial in enumerate(pending, start=1):
            command = build_trial_command(plan, trial)
            print(
                f"[{index}/{len(pending)}] START model={trial.model} "
                f"epochs={trial.num_train_epochs} lr={format_scientific(trial.learning_rate)} "
                f"seed={trial.seed} rank={trial.lora_rank} output={trial.output_dir}"
            )
            _append_manifest(plan, "started", trial, command=command)
            runner_error = None
            try:
                status = trial_runner(plan, trial)
            except SweepInterrupted as error:
                _append_manifest(plan, "interrupted", trial, signal=error.signum)
                print(f"Sweep interrupted; current trial stopped: {trial.output_dir}", file=sys.stderr)
                raise
            except (OSError, subprocess.SubprocessError) as error:
                status = 1
                runner_error = f"{type(error).__name__}: {error}"
            if status == 0:
                marker = trial.output_dir / plan.completion_marker
                marker.write_text(
                    json.dumps(_completion_record(plan, trial), ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8",
                )
                _append_manifest(plan, "succeeded", trial, exit_code=0)
                print(f"[{index}/{len(pending)}] DONE output={trial.output_dir}")
            else:
                failures.append((trial, status))
                details = {"exit_code": status}
                if runner_error is not None:
                    details["error"] = runner_error
                _append_manifest(plan, "failed", trial, **details)
                print(
                    f"[{index}/{len(pending)}] FAILED exit={status} output={trial.output_dir}",
                    file=sys.stderr,
                )
                if not plan.continue_on_error:
                    break

        if failures:
            print(f"Sweep finished with {len(failures)} failed trial(s).", file=sys.stderr)
            return 1
        print(f"Sweep finished successfully: {len(pending)} trial(s) completed.")
        return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run an SFT matrix sequentially")
    parser.add_argument("--config", required=True, help="Sweep matrix YAML")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Validate and print the expanded trial plan without creating files or training",
    )
    parser.add_argument(
        "--skip-completed", action="store_true",
        help="Skip only trials with a matching COMPLETED marker; incomplete directories still fail",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        plan = build_plan(args.config)
        if args.dry_run:
            print(f"Sweep {plan.name}: {len(plan.trials)} trial(s)")
            for index, trial in enumerate(plan.trials, start=1):
                print(f"{index:03d} {trial.output_dir}")
            return 0
        return execute_plan(plan, skip_completed=args.skip_completed)
    except SweepInterrupted as error:
        print(f"Sweep stopped by signal {error.signum}.", file=sys.stderr)
        return 128 + error.signum
    except (FileExistsError, OSError, ValueError) as error:
        print(f"Sweep configuration error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
