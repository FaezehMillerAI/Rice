"""Focused tests for the completed-adapter evaluation queue."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from sft.sweep import Trial, build_plan
from eval.tuned_sweep import (
    COMPLETION_FILENAME,
    EVALUATOR_MODES,
    FORBIDDEN_EVALUATOR_OPTIONS,
    METHOD_LABELS,
    _aggregate_rows,
    _completion_record,
    _is_completed,
    _validate_summary,
    build_jobs,
    execute,
    parse_args,
    preflight,
    validate_training_adapters,
)


SWEEP_CONFIG = "configs/sft/sweeps/epoch_grid_lr5e-4.yaml"


def _write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def _temporary_plan(root: Path, trials: tuple[Trial, ...]):
    original = build_plan(SWEEP_CONFIG)
    return replace(
        original,
        name="test-tuned-sweep",
        fingerprint="training-fingerprint",
        trials=trials,
        root_dir=root / "adapters",
        manifest=root / "training-manifest.jsonl",
        lock_file=root / "training.lock",
    )


def _write_completed_adapter(plan, trial: Trial) -> None:
    trial.output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(trial.output_dir / "adapter_config.json", {
        "base_model_name_or_path": "fixture/base-model",
    })
    _write_json(trial.output_dir / "run_config.json", {"model_name": trial.model})
    (trial.output_dir / "adapter_model.safetensors").write_bytes(b"adapter-weights")
    _write_json(trial.output_dir / plan.completion_marker, {
        "sweep": plan.name,
        "fingerprint": plan.fingerprint,
        "trial": trial.parameters(),
    })


def _single_trial(root: Path, *, name: str = "ep3_lr5e-4_seed42_r16") -> Trial:
    return Trial(
        model="qwen3-4b",
        learning_rate=5e-4,
        num_train_epochs=3,
        seed=42,
        lora_rank=16,
        lora_alpha=32,
        output_dir=root / "adapters" / "qwen3-4b" / name,
    )


def _result(*, score: float, n: int = 2) -> dict:
    return {
        "n": n,
        "final_score": score,
        "inference_errors": 0,
        "metrics": {
            name: {"value": index / 10}
            for index, name in enumerate((
                "behavior_correctness",
                "differential_f1",
                "groundedness",
                "schema_compliance",
                "latency_s",
                "predictor_memory_mib",
            ), start=1)
        },
    }


def _build_jobs(plan, output_root: Path, score_config: Path, arguments=None):
    with (
        patch("eval.tuned_sweep._evaluation_code_paths", return_value=[]),
        patch(
            "eval.tuned_sweep._evaluation_data_paths",
            return_value=[score_config],
        ),
    ):
        return build_jobs(plan, output_root, score_config, arguments or [])


class TunedSweepTests(unittest.TestCase):
    def test_current_epoch_grid_builds_60_unique_tuned_evaluation_jobs(self):
        source = build_plan(SWEEP_CONFIG)
        self.assertEqual(len(source.trials), 60)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trials = tuple(
                replace(
                    trial,
                    output_dir=(
                        root / "adapters" / trial.model / trial.output_dir.name
                    ),
                )
                for trial in source.trials
            )
            plan = _temporary_plan(root, trials)
            for trial in trials:
                _write_completed_adapter(plan, trial)
            score_config = root / "score.yaml"
            score_config.write_text("unified_weights: {}\n", encoding="utf-8")

            validate_training_adapters(plan)
            jobs = _build_jobs(plan, root / "reports", score_config)

        self.assertEqual(len(jobs), 60)
        self.assertEqual(len({job.output_dir for job in jobs}), 60)
        self.assertEqual(len(jobs) * len(EVALUATOR_MODES), 120)
        self.assertEqual({job.trial.model for job in jobs}, {
            "qwen2.5-1.5b", "qwen3-4b", "phi4-mini", "smollm3-3b",
            "qwen3.5-4b", "llama3.2-3b",
        })
        self.assertEqual(
            {job.trial.num_train_epochs for job in jobs}, set(range(1, 11)),
        )

    def test_training_marker_must_match_the_plan_and_trial(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trial = _single_trial(root)
            plan = _temporary_plan(root, (trial,))
            _write_completed_adapter(plan, trial)
            marker = trial.output_dir / plan.completion_marker

            record = json.loads(marker.read_text(encoding="utf-8"))
            record["fingerprint"] = "stale-training-sweep"
            _write_json(marker, record)
            with self.assertRaisesRegex(ValueError, "fingerprint does not match"):
                validate_training_adapters(plan)

            marker.unlink()
            with self.assertRaisesRegex(ValueError, "missing matching training marker"):
                validate_training_adapters(plan)

    def test_completed_report_aggregates_both_public_method_aliases(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trial = _single_trial(root)
            plan = _temporary_plan(root, (trial,))
            _write_completed_adapter(plan, trial)
            score_config = root / "score.yaml"
            score_config.write_text("fixture", encoding="utf-8")
            job = _build_jobs(
                plan, root / "reports", score_config, ["--limit", "2"],
            )[0]

            summary = {
                "run": {
                    "modes": list(EVALUATOR_MODES),
                    "benchmark": {"evaluated_cases": 2},
                    "model": {"variant": "tuned", "adapter": str(job.adapter_dir)},
                },
                "results": {
                    "model-only": _result(score=31.5),
                    "kg+model": _result(score=47.0),
                },
            }
            _write_json(job.output_dir / "summary.json", summary)
            (job.output_dir / "predictions.jsonl").write_text(
                "".join(
                    json.dumps({"mode": mode}) + "\n"
                    for mode in EVALUATOR_MODES
                    for _ in range(2)
                ),
                encoding="utf-8",
            )
            _write_json(
                job.output_dir / COMPLETION_FILENAME, _completion_record(job),
            )

            self.assertTrue(_is_completed(job))
            rows, pairs = _aggregate_rows((job,))
            self.assertEqual(len(rows), 2)
            self.assertEqual(len(pairs), 1)
            self.assertEqual(
                {(row["evaluator_mode"], row["method"]) for row in rows},
                set(METHOD_LABELS.items()),
            )
            self.assertEqual(pairs[0]["kg_score_delta"], 15.5)

            (job.output_dir / "predictions.jsonl").write_text(
                "".join(
                    json.dumps({"mode": mode}) + "\n"
                    for mode in ("model-only", "model-only", "kg+model")
                ),
                encoding="utf-8",
            )
            self.assertFalse(_is_completed(job))

    def test_summary_requires_exact_modes_and_per_mode_case_counts(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trial = _single_trial(root)
            plan = _temporary_plan(root, (trial,))
            _write_completed_adapter(plan, trial)
            score_config = root / "score.yaml"
            score_config.write_text("fixture", encoding="utf-8")
            job = _build_jobs(plan, root / "reports", score_config)[0]
            summary_path = job.output_dir / "summary.json"
            predictions_path = job.output_dir / "predictions.jsonl"
            summary = {
                "run": {
                    "modes": list(EVALUATOR_MODES),
                    "benchmark": {"evaluated_cases": 2},
                    "model": {"variant": "tuned", "adapter": str(job.adapter_dir)},
                },
                "results": {
                    "model-only": _result(score=31.5),
                    "kg+model": _result(score=47.0),
                },
            }
            predictions = [
                {"mode": mode}
                for mode in EVALUATOR_MODES
                for _ in range(2)
            ]

            def write_report(selected_summary=summary, selected_predictions=predictions):
                _write_json(summary_path, selected_summary)
                predictions_path.write_text(
                    "".join(json.dumps(row) + "\n" for row in selected_predictions),
                    encoding="utf-8",
                )

            write_report()
            self.assertEqual(_validate_summary(job.output_dir, job), summary)

            extra_mode = json.loads(json.dumps(summary))
            extra_mode["results"]["kg-only"] = _result(score=1.0)
            write_report(extra_mode)
            with self.assertRaisesRegex(ValueError, "unexpected modes"):
                _validate_summary(job.output_dir, job)

            wrong_result_count = json.loads(json.dumps(summary))
            wrong_result_count["results"]["kg+model"]["n"] = 3
            write_report(wrong_result_count)
            with self.assertRaisesRegex(ValueError, "invalid case counts"):
                _validate_summary(job.output_dir, job)

            write_report(summary, [
                {"mode": "model-only"},
                {"mode": "model-only"},
                {"mode": "model-only"},
                {"mode": "kg+model"},
            ])
            with self.assertRaisesRegex(ValueError, "mode counts"):
                _validate_summary(job.output_dir, job)

    def test_preflight_rejects_an_existing_empty_output_directory(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trial = _single_trial(root)
            plan = _temporary_plan(root, (trial,))
            _write_completed_adapter(plan, trial)
            score_config = root / "score.yaml"
            score_config.write_text("fixture", encoding="utf-8")
            job = _build_jobs(plan, root / "reports", score_config)[0]

            job.output_dir.mkdir(parents=True)
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                preflight((job,), skip_completed=False)
            with self.assertRaisesRegex(FileExistsError, "Refusing to overwrite"):
                preflight((job,), skip_completed=True)

    def test_execute_records_one_failed_event_when_runner_raises_value_error(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trial = _single_trial(root)
            plan = _temporary_plan(root, (trial,))
            _write_completed_adapter(plan, trial)
            score_config = root / "score.yaml"
            score_config.write_text("fixture", encoding="utf-8")
            output_root = root / "reports"
            job = _build_jobs(plan, output_root, score_config)[0]

            def failing_runner(*_args):
                raise ValueError("simulated summary failure")

            status = execute(
                (job,),
                output_root=output_root,
                score_config=score_config,
                evaluator_args=[],
                skip_completed=False,
                fail_fast=False,
                lock_file=root / "evaluation.lock",
                job_runner=failing_runner,
            )

            self.assertEqual(status, 1)
            records = [
                json.loads(line)
                for line in (output_root / "manifest.jsonl").read_text(
                    encoding="utf-8",
                ).splitlines()
            ]
            failed = [record for record in records if record["event"] == "failed"]
            self.assertEqual([record["event"] for record in records], ["started", "failed"])
            self.assertEqual(len(failed), 1)
            self.assertEqual(failed[0]["exit_code"], 1)
            self.assertEqual(
                failed[0]["error"], "ValueError: simulated summary failure",
            )

    def test_core_evaluator_options_cannot_be_forwarded_after_separator(self):
        for option in sorted(FORBIDDEN_EVALUATOR_OPTIONS):
            with self.subTest(option=option):
                with self.assertRaisesRegex(ValueError, "cannot be overridden"):
                    parse_args([
                        "--output-root", "reports", "--", f"{option}=override",
                    ])

        args, forwarded = parse_args([
            "--output-root", "reports", "--", "--limit", "2", "--no-warmup",
        ])
        self.assertEqual(args.output_root, "reports")
        self.assertEqual(forwarded, ["--limit", "2", "--no-warmup"])


if __name__ == "__main__":
    unittest.main()
