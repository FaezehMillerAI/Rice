"""Checks for SFT matrix expansion, commands and serial queue safeguards."""

from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest

from sft.sweep import (
    SweepPlan, Trial, build_plan, build_trial_command, execute_plan, preflight,
    prepare_snapshots,
)
from sft.trainer import load_config


SWEEP_CONFIG = "configs/sft/sweeps/epoch_grid_lr5e-4.yaml"
QWEN4B_SWEEP_CONFIG = "configs/sft/sweeps/qwen4b_epoch_lr_grid.yaml"


class SweepTests(unittest.TestCase):
    def test_qwen4b_epoch_lr_grid_expands_to_54_unique_trials(self):
        plan = build_plan(QWEN4B_SWEEP_CONFIG)

        self.assertEqual(plan.name, "qwen4b_epoch_lr_grid_bf16")
        self.assertEqual(len(plan.trials), 54)
        self.assertEqual(len({trial.output_dir for trial in plan.trials}), 54)
        self.assertEqual(
            {trial.model for trial in plan.trials},
            {"qwen3-4b", "qwen3.5-4b"},
        )
        self.assertEqual(
            {trial.learning_rate for trial in plan.trials},
            {1e-4, 5e-4, 1e-3},
        )
        self.assertEqual(
            {trial.num_train_epochs for trial in plan.trials},
            {1, 2, 3},
        )
        self.assertEqual({trial.seed for trial in plan.trials}, {42})
        self.assertEqual({trial.lora_rank for trial in plan.trials}, {8, 16, 32})
        self.assertEqual({trial.lora_alpha for trial in plan.trials}, {16, 32, 64})
        self.assertEqual(
            {(trial.lora_rank, trial.lora_alpha) for trial in plan.trials},
            {(8, 16), (16, 32), (32, 64)},
        )
        base = load_config(plan.base_config, "qwen3-4b")
        self.assertEqual(base["logging"]["eval_steps"], 5)
        self.assertEqual(base["logging"]["save_steps"], 5)
        self.assertFalse(base["quantization"]["load_in_4bit"])
        self.assertTrue(base["training"]["load_best_model_at_end"])
        self.assertTrue(all(
            trial.output_dir.parts[-3] == "qwen4b_epoch_lr_grid_bf16"
            for trial in plan.trials
        ))

    def test_epoch_grid_expands_to_60_unique_trials(self):
        plan = build_plan(SWEEP_CONFIG)
        self.assertEqual(len(plan.trials), 60)
        self.assertEqual(len({trial.output_dir for trial in plan.trials}), 60)
        self.assertEqual({trial.model for trial in plan.trials}, {
            "qwen2.5-1.5b", "qwen3-4b", "phi4-mini", "smollm3-3b",
            "qwen3.5-4b", "llama3.2-3b",
        })
        self.assertEqual({trial.learning_rate for trial in plan.trials}, {5e-4})
        self.assertEqual({trial.num_train_epochs for trial in plan.trials}, set(range(1, 11)))
        self.assertEqual({trial.seed for trial in plan.trials}, {42})
        self.assertEqual({trial.lora_rank for trial in plan.trials}, {16})
        self.assertEqual({trial.lora_alpha for trial in plan.trials}, {32})

        trial = plan.trials[0]
        self.assertEqual(
            trial.output_dir.name, "ep1_lr5e-4_seed42_r16",
        )
        command = build_trial_command(plan, trial)
        self.assertEqual(
            command[command.index("--config") + 1], str(plan.base_config_snapshot),
        )
        self.assertIn("--learning-rate", command)
        self.assertIn("--seed", command)
        self.assertIn("--lora-rank", command)
        self.assertIn("--lora-alpha", command)
        self.assertIn("--num-train-epochs", command)
        self.assertNotIn("--load-best-model-at-end", command)
        self.assertNotIn("--no-load-best-model-at-end", command)
        self.assertNotIn("--background", command)

    def test_lora_alpha_is_derived_as_twice_each_rank_without_extra_grid_axis(self):
        original = build_plan(SWEEP_CONFIG)
        source = original.source.read_text(encoding="utf-8")
        source = source.replace("lora_rank: [16]", "lora_rank: [8, 16]")
        with tempfile.TemporaryDirectory() as temporary:
            config_path = Path(temporary) / "rank_grid.yaml"
            config_path.write_text(source, encoding="utf-8")
            plan = build_plan(config_path)
        self.assertEqual(len(plan.trials), 120)
        self.assertEqual(
            {(trial.lora_rank, trial.lora_alpha) for trial in plan.trials},
            {(8, 16), (16, 32)},
        )

    def test_snapshot_config_points_every_child_to_frozen_datasets(self):
        original = build_plan(SWEEP_CONFIG)
        source = original.source.read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = source.replace(
                "root_dir: outputs/sft/sweeps", f"root_dir: {root / 'outputs'}",
            ).replace(
                "lock_file: outputs/sft/.training_queue.lock",
                f"lock_file: {root / 'queue.lock'}",
            )
            config_path = root / "sweep.yaml"
            config_path.write_text(source, encoding="utf-8")
            plan = build_plan(config_path)
            prepare_snapshots(plan)
            config = load_config(plan.base_config_snapshot, "qwen3-4b")
            self.assertEqual(
                config["dataset"]["train_data_path"], str(plan.train_data_snapshot),
            )
            self.assertEqual(
                config["dataset"]["val_data_path"], str(plan.validation_data_snapshot),
            )
            self.assertEqual(plan.train_data_snapshot.read_bytes(), plan.train_data_contents)
            self.assertEqual(
                plan.validation_data_snapshot.read_bytes(), plan.validation_data_contents,
            )

    def test_queue_is_serial_continues_after_failure_and_marks_only_success(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trials = tuple(
                Trial(
                    model="qwen3-4b", learning_rate=5e-4, num_train_epochs=epoch,
                    seed=42, lora_rank=16, lora_alpha=32,
                    output_dir=root / f"ep{epoch}",
                )
                for epoch in (1, 2, 3)
            )
            original = build_plan(SWEEP_CONFIG)
            plan = replace(
                original, name="test", trials=trials, root_dir=root,
                manifest=root / "manifest.jsonl", lock_file=root / "queue.lock",
                source_snapshot=root / "sweep.snapshot.yaml",
                base_config_snapshot=root / "base.snapshot.yaml",
                train_data_snapshot=root / "inputs" / "train.json",
                validation_data_snapshot=root / "inputs" / "validation.json",
            )
            calls = []

            def fake_runner(_plan: SweepPlan, trial: Trial) -> int:
                calls.append(trial.num_train_epochs)
                trial.output_dir.mkdir(parents=True)
                if trial.num_train_epochs == 2:
                    raise OSError("simulated launcher failure")
                return 0

            self.assertEqual(execute_plan(plan, trial_runner=fake_runner), 1)
            self.assertEqual(calls, [1, 2, 3])
            self.assertEqual(plan.source_snapshot.read_bytes(), plan.source_contents)
            self.assertEqual(plan.base_config_snapshot.read_bytes(), plan.base_config_contents)
            self.assertEqual(plan.train_data_snapshot.read_bytes(), plan.train_data_contents)
            self.assertEqual(
                plan.validation_data_snapshot.read_bytes(), plan.validation_data_contents,
            )
            self.assertTrue((trials[0].output_dir / plan.completion_marker).is_file())
            self.assertFalse((trials[1].output_dir / plan.completion_marker).exists())
            self.assertTrue((trials[2].output_dir / plan.completion_marker).is_file())
            events = [
                json.loads(line)["event"]
                for line in plan.manifest.read_text(encoding="utf-8").splitlines()
            ]
            self.assertEqual(events, [
                "started", "succeeded", "started", "failed", "started", "succeeded",
            ])

    def test_skip_completed_requires_a_matching_marker_and_rejects_incomplete_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            trial = Trial(
                model="qwen3-4b", learning_rate=5e-4, num_train_epochs=1,
                seed=42, lora_rank=16, lora_alpha=32, output_dir=root / "trial",
            )
            original = build_plan(SWEEP_CONFIG)
            plan = replace(
                original, name="test", trials=(trial,), root_dir=root,
                manifest=root / "manifest.jsonl", lock_file=root / "queue.lock",
                source_snapshot=root / "sweep.snapshot.yaml",
                base_config_snapshot=root / "base.snapshot.yaml",
                train_data_snapshot=root / "inputs" / "train.json",
                validation_data_snapshot=root / "inputs" / "validation.json",
            )

            def successful_runner(_plan: SweepPlan, selected: Trial) -> int:
                selected.output_dir.mkdir(parents=True)
                return 0

            self.assertEqual(execute_plan(plan, trial_runner=successful_runner), 0)
            self.assertEqual(preflight(plan, skip_completed=True), ())
            with self.assertRaises(FileExistsError):
                preflight(plan, skip_completed=False)

            marker = trial.output_dir / plan.completion_marker
            record = json.loads(marker.read_text(encoding="utf-8"))
            record["trial"]["seed"] = 999
            marker.write_text(json.dumps(record), encoding="utf-8")
            with self.assertRaises(FileExistsError):
                preflight(plan, skip_completed=True)

    def test_unsafe_name_and_misspelled_grid_key_are_rejected(self):
        original = build_plan(SWEEP_CONFIG)
        source = original.source.read_text(encoding="utf-8")
        variants = {
            "unsafe name": source.replace("name: epoch_grid_lr5e-4", "name: ../escape"),
            "unknown grid key": source.replace("learning_rate:", "learning_rates:"),
        }
        with tempfile.TemporaryDirectory() as temporary:
            for label, contents in variants.items():
                with self.subTest(label=label):
                    path = Path(temporary) / f"{label.replace(' ', '_')}.yaml"
                    path.write_text(contents, encoding="utf-8")
                    with self.assertRaises(ValueError):
                        build_plan(path)


if __name__ == "__main__":
    unittest.main()
