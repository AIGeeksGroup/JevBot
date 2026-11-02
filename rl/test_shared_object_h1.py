"""Synthetic integration checks for the shared Object-H1 research command.

No simulator, credential, network request, or real-data training is used here.
The fixtures retain the registered 16 TRAIN / 4 outer-validation case split.
"""
from __future__ import annotations

from copy import deepcopy
import contextlib
import hashlib
import importlib
import inspect
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch

import world_model as wm
from test_wm_history_recovery import write_data


class Fixture:
    """Complete public artifacts, not hand-constructed CLI internal objects."""
    def __init__(self, root):
        self.root = Path(root)
        self.data = self.root / "merged.npz"
        arrays, reps = write_data(self.data, cases=tuple(f"case-{i:02d}" for i in range(20)),
                                  seed=71, length=12)
        arrays["case_uids"] = np.asarray([hashlib.sha256(f"physical-{i}".encode()).hexdigest()
                                          for i in range(20)])
        arrays["episode_uids"] = np.asarray([hashlib.sha256(f"rollout-{i}".encode()).hexdigest()
                                             for i in range(20)])
        # Every case has both moving and stationary Object targets. Preserve exact
        # within-rollout state chains and the original fixed anchor.
        for eid in range(20):
            obj = np.asarray([.3, .2, .8], np.float32)
            for row in np.flatnonzero(arrays["episode_ids"] == eid):
                arrays["states"][row, 7:10] = obj
                delta = (np.zeros(3, np.float32) if row % 3 == 0 else
                         .002 * reps[np.arange(3), arrays["actions"][row, :3]].astype(np.float32))
                obj = obj + delta
                arrays["next_states"][row, 7:10] = obj
        arrays["episode_success"] = np.arange(20) % 2 == 0
        arrays["episode_success_of_transition"] = arrays["episode_success"][arrays["episode_ids"]]
        self.arrays = arrays
        np.savez_compressed(self.data, **arrays)
        self.scheme = self.root / "scheme.json"
        self.scheme.write_text(json.dumps({"reps": reps.tolist(), "n_bins": 3, "horizon": 1}), encoding="utf-8")
        contract = wm.load_data_contract(self.data)
        self.case_plan = self.root / "case_plan.json"
        frozen = {"schema": "jevbot-recovery-case-plan-v1", "task": "move",
                  "state_contract": contract["state_contract"], "scheme_fp": contract["scheme_fp"],
                  "goal_spec": contract["goal_specs"]["move"], "sealed_init_start": 40,
                  "train": [{"case_uid": str(arrays["case_uids"][i]), "init_idx": i+10, "seed": i}
                            for i in range(16)],
                  "validation": [{"case_uid": str(arrays["case_uids"][i]), "init_idx": i+10, "seed": i}
                                 for i in range(16, 20)]}
        self.case_plan.write_text(json.dumps(frozen), encoding="utf-8")
        sha = hashlib.sha256(self.case_plan.read_bytes()).hexdigest()
        train = np.flatnonzero(arrays["episode_ids"] < 16)
        val = np.flatnonzero(arrays["episode_ids"] >= 16)
        ref = wm.ResidualEnsemble(hidden=8, layers=1, n_models=1)
        self.reference = self.root / "reference.pt"
        torch.save({"state_dict": ref.state_dict(),
                    "config": {"hidden": 8, "layers": 1, "n_models": 1, "scheme_fp": contract["scheme_fp"]},
                    "data_identity": wm.data_fingerprint(self.data), "data_contract": contract,
                    "case_plan_sha256": sha,
                    "split": {"by": "case", "case_plan_sha256": sha},
                    "train_idx": torch.from_numpy(train), "val_idx": torch.from_numpy(val)}, self.reference)
        self.plan = self.root / "object_h1_plan.json"
        self.train_cases = set(map(str, arrays["case_uids"][:16]))
        self.outer_cases = set(map(str, arrays["case_uids"][16:]))

    def common(self):
        return ["--data", str(self.data), "--scheme", str(self.scheme),
                "--case-plan", str(self.case_plan), "--reference-checkpoint", str(self.reference)]


class SharedObjectH1CLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.cli = importlib.import_module("shared_object_h1")

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="jevbot_object_h1_")
        self.root = Path(self.temp.name)
        self.fixture = Fixture(self.root)

    def tearDown(self):
        self.temp.cleanup()

    def invoke(self, arguments):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return self.cli.main(arguments)

    def create_plan(self):
        self.assertEqual(self.invoke(["plan", *self.fixture.common(), "--out", str(self.fixture.plan)]), 0)
        return json.loads(self.fixture.plan.read_text(encoding="utf-8"))

    def run_args(self, output=None):
        return ["run", *self.fixture.common(), "--plan", str(self.fixture.plan),
                "--out-dir", str(output or self.root / "run"),
                "--folds", "fold0", "fold1", "--arms", "zero_history", "causal_delta",
                "--seeds", "0", "1", "2", "--steps", "3", "--batch-size", "4",
                "--hidden", "8", "--layers", "1", "--eval-every", "1", "--device", "cpu", "--threads", "1"]

    def assert_rejected_before_training(self, arguments):
        with mock.patch.object(torch.optim, "Adam", side_effect=AssertionError("optimizer must not start")) as optimizer:
            with self.assertRaises(SystemExit) as caught:
                self.invoke(arguments)
            self.assertEqual(caught.exception.code, 2)
            optimizer.assert_not_called()

    def test_entry_requires_explicit_public_artifacts(self):
        result = subprocess.run([sys.executable, str(Path(self.cli.__file__)), "run"],
                                capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--data", result.stderr)
        self.assertIn("--plan", result.stderr)

    def test_registered_snapshots_are_fixed_and_tiny_runs_only_snapshot_the_final_step(self):
        self.assertEqual(self.cli.snapshot_steps(3000), (1000, 3000))
        self.assertEqual(self.cli.snapshot_steps(3), (3,))

    def test_public_plan_preserves_two_physical_case_folds_and_all_outer_exclusions(self):
        plan = self.create_plan()
        self.assertEqual(set(plan["original_validation_cases"]), self.fixture.outer_cases)
        for fold in ("fold0", "fold1"):
            train = set(plan["folds"][fold]["train_cases"])
            development = set(plan["folds"][fold]["development_cases"])
            self.assertEqual(len(train), 8)
            self.assertEqual(len(development), 8)
            self.assertFalse(train & development)
            self.assertEqual(train | development, self.fixture.train_cases)
            self.assertFalse((train | development) & self.fixture.outer_cases)
        self.assertEqual(set(plan["folds"]["fold0"]["train_cases"]),
                         set(plan["folds"]["fold1"]["development_cases"]))
        self.assertTrue(plan["diagnostic_only"])
        self.assertFalse(plan["bptt_started"])
        self.assertEqual(plan["gate_status"], "not_evaluated")
        self.assertTrue(all(len(value) == 64 for value in plan["source_hashes"].values()))

    def test_existing_plans_and_output_directories_are_preserved(self):
        self.fixture.plan.write_text("keep-existing-plan", encoding="utf-8")
        self.assert_rejected_before_training(["plan", *self.fixture.common(), "--out", str(self.fixture.plan)])
        self.assertEqual(self.fixture.plan.read_text(), "keep-existing-plan")
        self.fixture.plan.unlink()
        self.create_plan()
        output = self.root / "existing"
        output.mkdir()
        (output / "keep.txt").write_text("sentinel", encoding="utf-8")
        self.assert_rejected_before_training(self.run_args(output))
        self.assertEqual((output / "keep.txt").read_text(), "sentinel")
        self.assertFalse((output / "summary.json").exists())

    def test_stale_data_identity_and_edited_fold_plan_fail_before_training(self):
        plan = self.create_plan()
        plan["data_identity"] = "changed-input"
        self.fixture.plan.write_text(json.dumps(plan), encoding="utf-8")
        self.assert_rejected_before_training(self.run_args())
        self.assertFalse((self.root / "run").exists())
        self.fixture.plan.unlink()
        self.create_plan()
        arrays = dict(self.fixture.arrays)
        arrays["actions"] = arrays["actions"].copy()
        arrays["actions"][0, 0] = (arrays["actions"][0, 0] + 1) % 3
        np.savez_compressed(self.fixture.data, **arrays)
        self.assert_rejected_before_training(self.run_args())
        self.assertFalse((self.root / "run").exists())

    def test_outer_validation_cannot_be_injected_into_fold_training(self):
        plan = self.create_plan()
        plan["folds"]["fold0"]["train_cases"][0] = next(iter(self.fixture.outer_cases))
        self.fixture.plan.write_text(json.dumps(plan), encoding="utf-8")
        self.assert_rejected_before_training(self.run_args())
        self.assertFalse((self.root / "run").exists())

    def test_invalid_budgets_duplicates_and_arms_fail_before_training(self):
        self.create_plan()
        for extra in (["--steps", "0"], ["--batch-size", "0"], ["--hidden", "0"],
                      ["--layers", "0"], ["--threads", "0"], ["--eval-every", "0"],
                      ["--lr", "nan"], ["--lr", "0"], ["--seeds", "0", "0"],
                      ["--folds", "fold0", "fold0"], ["--arms", "causal_delta", "causal_delta"],
                      ["--arms", "unregistered"], ["--folds", "outer_validation"]):
            with self.subTest(extra=extra):
                self.assert_rejected_before_training([*self.run_args(), *extra])
                self.assertFalse((self.root / "run").exists())

    def test_twelve_tiny_models_preserve_pairing_holdout_scope_and_fixed_last_selection(self):
        self.create_plan()
        captured = []
        observed_models = set()
        evaluation_rows = []
        forward = self.cli.ObjectH1.forward
        evaluate = self.cli.evaluate_h1
        predict = self.cli.predict_h1

        def checked_forward(model, features):
            self.assertEqual(features.shape[-1], 27)
            if model not in observed_models:
                observed_models.add(model)
                captured.append((model, {name: value.detach().clone() for name, value in model.state_dict().items()},
                                 features.detach().clone()))
            value = forward(model, features)
            self.assertEqual(value.shape[-1], 3)
            return value

        def checked_rows(function, model, data, rows, *args, **kwargs):
            rows = np.asarray(rows)
            self.assertFalse(np.intersect1d(rows, data.val_rows).size)
            self.assertTrue(np.isin(rows, data.train_rows).all())
            self.assertEqual(len(set(data.row_cases[rows])), 8)
            evaluation_rows.append(rows.copy())
            return function(model, data, rows, *args, **kwargs)

        def checked_evaluate(model, data, rows, *args, **kwargs):
            return checked_rows(evaluate, model, data, rows, *args, **kwargs)

        def checked_predict(model, data, rows, *args, **kwargs):
            return checked_rows(predict, model, data, rows, *args, **kwargs)

        with mock.patch.object(self.cli.ObjectH1, "forward", new=checked_forward), \
             mock.patch.object(self.cli, "evaluate_h1", side_effect=checked_evaluate), \
             mock.patch.object(self.cli, "predict_h1", side_effect=checked_predict), \
             mock.patch.object(wm, "rollout_error", side_effect=AssertionError("No H8 or full-state rollout is allowed")):
            self.assertEqual(self.invoke(self.run_args()), 0)
        output = self.root / "run"
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "complete")
        self.assertTrue(summary["diagnostic_only"])
        self.assertTrue(summary["object_h1_only"])
        self.assertFalse(summary["bptt_started"])
        self.assertFalse(summary["original_validation_forward_evaluated"])
        self.assertEqual(summary["gate_status"], "not_evaluated")
        self.assertEqual(len(summary["entries"]), 12)
        self.assertEqual(len(captured), 12)
        self.assertTrue(evaluation_rows)
        self.assertFalse(summary["research_screen"]["registered_matrix_complete"])
        self.assertEqual(summary["research_screen"]["outcome"], "incomplete_diagnostic")
        for filename, sha in summary["source_sha256"].items():
            expected = hashlib.sha256(Path(self.cli.__file__).with_name(filename).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            self.assertEqual(sha, expected)
        pairs = {}
        for entry, (actual_model, initial, initial_features) in zip(summary["entries"], captured):
            with self.subTest(fold=entry["fold"], seed=entry["seed"], arm=entry["arm"]):
                pairs.setdefault((entry["fold"], entry["seed"]), []).append((entry, initial_features))
                self.assertEqual(entry["initial_state_sha256"], self.cli.state_hash(initial))
                # Zero final-layer initialization makes both initial predictions persistence.
                torch.testing.assert_close(initial["net.2.weight"], torch.zeros_like(initial["net.2.weight"]))
                torch.testing.assert_close(initial["net.2.bias"], torch.zeros_like(initial["net.2.bias"]))
                self.assertFalse(set(entry["train_cases"]) & set(entry["development_cases"]))
                self.assertEqual(len(entry["train_cases"]), 8)
                self.assertEqual(len(entry["development_cases"]), 8)
                self.assertEqual(set(entry["train_cases"]) | set(entry["development_cases"]), self.fixture.train_cases)
                folder = output / entry["fold"] / f"seed-{entry['seed']}" / entry["arm"]
                self.assertEqual(entry["primary_checkpoint"], "last.pt")
                self.assertEqual(entry["last_step"], 3)
                self.assertEqual(entry["snapshots"], ["step-3.pt"])
                last = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
                snap = torch.load(folder / "step-3.pt", map_location="cpu", weights_only=True)
                best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
                self.assertEqual(last["step"], 3)
                self.assertEqual(last["selection_source"], "fixed_last_step")
                self.assertEqual(best["selection_source"], "training_loss_only")
                self.assertEqual(best["step"], entry["best_step"])
                self.assertTrue(last["object_h1_only"])
                self.assertTrue(last["diagnostic_only"])
                self.assertFalse(last["full_state_predicted"])
                self.assertEqual(last["model_config"]["input_dimensions"], 27)
                self.assertEqual(last["model_config"]["output_dimensions"], 3)
                self.assertNotIn("state_dict", last)
                with self.assertRaises((KeyError, ValueError)):
                    wm.load_model(folder / "last.pt", "cpu")
                for name, value in last["model_state_dict"].items():
                    torch.testing.assert_close(value, actual_model.state_dict()[name])
                    torch.testing.assert_close(value, snap["model_state_dict"][name])
                schedule = np.load(output / "sampling" / f"{entry['fold']}-seed{entry['seed']}.npy", allow_pickle=False)
                self.assertEqual(schedule.shape, (3, 4))
                self.assertEqual(hashlib.sha256(schedule.tobytes()).hexdigest(), entry["sample_schedule_sha256"])
                scheduled_cases = self.fixture.arrays["case_uids"][self.fixture.arrays["episode_ids"][schedule]]
                self.assertTrue(set(scheduled_cases.ravel()) <= set(entry["train_cases"]))
                self.assertEqual(self.cli.identity(entry["normalizer"]), entry["normalizer_sha256"])
                self.assertEqual(set(entry["normalizer"]["train_cases"]), set(entry["train_cases"]))
                self.assertFalse(entry["normalizer"]["target_normalized"])
                history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
                self.assertEqual([row["step"] for row in history], [0, 1, 2, 3, 4])
                self.assertEqual(entry["history_rows"], len(history))
                self.assertEqual(history[-1]["shared_object_h1/completed"], 1)
                self.assertEqual(entry["telemetry_status"], "disabled")
                self.assertTrue(all(np.isfinite(row["train/loss"]) for row in history[:-1]))
                for split in ("train", "development"):
                    score = entry[split]
                    self.assertEqual(score["horizon"], 1)
                    self.assertEqual(score["n_cases"], 8)
                    self.assertEqual(score["n_rows"], 96)
                    for family in ("learned", "persistence", "constant_delta"):
                        self.assertEqual(score[family]["all"]["windows"], score["n_rows"])
                        self.assertIn("false_motion", score[family]["stationary"])
                        self.assertIn("obj_mm", score[family]["moving"]["case_equal"])
                for trace in entry["trace_files"]:
                    with np.load(folder / trace, allow_pickle=False) as arrays:
                        self.assertTrue(set(arrays["case_uids"]) <= self.fixture.train_cases)
        for key, pair in pairs.items():
            with self.subTest(pair=key):
                self.assertEqual(len(pair), 2)
                left, right = pair
                for field in ("initial_state_sha256", "sample_schedule_sha256", "normalizer_sha256"):
                    self.assertEqual(left[0][field], right[0][field])
                torch.testing.assert_close(left[1][:, :20], right[1][:, :20])
                self.assertTrue((left[1][:, 20:] == 0).all())
                self.assertTrue((right[1][:, 20:] != 0).any())
                for split in ("train", "development"):
                    self.assertEqual(left[0][split]["query_identity"], right[0][split]["query_identity"])
        self.assert_no_full_state_metric_keys(summary)

    def assert_no_full_state_metric_keys(self, value):
        if isinstance(value, dict):
            for key, child in value.items():
                self.assertNotIn("eef", key.lower())
                self.assertNotIn("h8", key.lower())
                self.assert_no_full_state_metric_keys(child)
        elif isinstance(value, list):
            for child in value:
                self.assert_no_full_state_metric_keys(child)

    def test_wandb_failures_keep_science_complete_local_and_do_not_expose_error_text(self):
        self.create_plan()
        # Importing the credential helper is safe; every credential-bearing call
        # is mocked, so no real key file or cached credential is read by this test.
        sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
        credentials = importlib.import_module("wandb_credentials")
        marker = "synthetic-sdk-error-must-not-appear"
        for failure in ("init", "log"):
            output = self.root / f"network-{failure}"
            run = types.SimpleNamespace(log=mock.Mock(side_effect=RuntimeError(marker)),
                                        finish=mock.Mock(side_effect=RuntimeError(marker)))
            fake = types.ModuleType("wandb")
            fake.Settings = lambda **kwargs: kwargs
            fake.init = mock.Mock(side_effect=RuntimeError(marker)) if failure == "init" else mock.Mock(return_value=run)
            captured = io.StringIO()
            arguments = [*self.run_args(output), "--folds", "fold0", "--seeds", "0",
                         "--wandb-project", "synthetic-project"]
            with self.subTest(failure=failure), \
                 mock.patch.dict(sys.modules, {"wandb": fake}), \
                 mock.patch.object(credentials, "configure_wandb", return_value={"base_url": "https://api.wandb.ai"}) as configure, \
                 mock.patch.object(credentials, "read_wandb_key", side_effect=AssertionError("No credential may be read")), \
                 contextlib.redirect_stdout(captured), contextlib.redirect_stderr(captured):
                self.assertEqual(self.cli.main(arguments), 0)
            self.assertTrue(configure.called)
            self.assertNotIn(marker, captured.getvalue())
            summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "complete")
            self.assertEqual(len(summary["entries"]), 2)
            self.assertTrue(all(entry["telemetry_status"] == "offline" for entry in summary["entries"]))
            for path in output.rglob("*.json*"):
                self.assertNotIn(marker, path.read_text(encoding="utf-8"))

    def test_primary_uses_last_weights_even_when_train_best_is_initial(self):
        self.create_plan()
        arguments = [*self.run_args(), "--folds", "fold0", "--arms", "zero_history",
                     "--seeds", "0", "--lr", "0.1"]
        self.assertEqual(self.invoke(arguments), 0)
        output = self.root / "run"
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        entry = summary["entries"][0]
        folder = output / "fold0/seed-0/zero_history"
        best = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
        last = torch.load(folder / "last.pt", map_location="cpu", weights_only=True)
        self.assertEqual(entry["best_step"], 0)
        self.assertEqual(best["step"], 0)
        self.assertEqual(last["step"], 3)
        self.assertEqual(last["selection_source"], "fixed_last_step")
        self.assertNotEqual(self.cli.state_hash(best["model_state_dict"]),
                            self.cli.state_hash(last["model_state_dict"]))
        data = self.cli.load_fit_data(self.fixture.data, self.fixture.scheme,
                                     self.fixture.case_plan, self.fixture.reference)
        plan = json.loads(self.fixture.plan.read_text(encoding="utf-8"))
        _, development = self.cli.fold_rows(data, plan, "fold0")
        model = self.cli.ObjectH1(hidden=8, layers=1)
        model.load_state_dict(last["model_state_dict"])
        replay = self.cli.evaluate_h1(model, data, development, "zero_history", entry["normalizer"])
        self.assertEqual(replay, entry["development"])

    def decision_fixture(self):
        args = types.SimpleNamespace(folds=["fold0", "fold1"], arms=["zero_history", "causal_delta"],
            seeds=[0, 1, 2], steps=3000, hidden=128, layers=2, batch_size=128, lr=.001)
        def group(value):
            return {"case_equal": {"cases": 8, "obj_mm": value}, "windows": 96}
        entries = []
        for fold in args.folds:
            for seed in args.seeds:
                for arm in args.arms:
                    entries.append({"fold": fold, "seed": seed, "arm": arm, "development": {
                        "learned": {"moving": group(5.), "stationary": group(1.)},
                        "persistence": {"moving": group(10.), "stationary": group(0.)},
                        "constant_delta": {"moving": group(12.), "stationary": group(2.)}}})
        return args, entries

    def test_research_screen_requires_registered_complete_matrix_and_budget(self):
        args, entries = self.decision_fixture()
        result = self.cli.research_screen(entries, args)
        self.assertTrue(result["registered_matrix_complete"])
        self.assertEqual(result["outcome"], "both_arms_clear_research_screen")
        for key, value in (("steps", 3), ("steps", 3001), ("hidden", 8), ("layers", 1),
                           ("batch_size", 4), ("lr", .01)):
            changed = deepcopy(args)
            setattr(changed, key, value)
            with self.subTest(key=key, value=value):
                self.assertFalse(self.cli.research_screen(entries, changed)["registered_matrix_complete"])
        duplicated = deepcopy(entries)
        duplicated[-1] = deepcopy(duplicated[0])
        self.assertFalse(self.cli.research_screen(duplicated, args)["registered_matrix_complete"])
        self.assertFalse(self.cli.research_screen(entries[:-1], args)["registered_matrix_complete"])

    def test_research_screen_requires_joint_moving_static_gains_in_two_distinct_seeds(self):
        args, entries = self.decision_fixture()
        for entry in entries:
            if entry["arm"] == "zero_history" and entry["fold"] == "fold0":
                if entry["seed"] == 0:
                    entry["development"]["learned"]["stationary"]["case_equal"]["obj_mm"] = 3.
                if entry["seed"] == 1:
                    entry["development"]["learned"]["moving"]["case_equal"]["obj_mm"] = 9.
        result = self.cli.research_screen(entries, args)
        self.assertEqual(result["arms"]["zero_history"]["folds"]["fold0"]["passing_seeds"], [2])
        self.assertFalse(result["arms"]["zero_history"]["passed"])
        self.assertTrue(result["arms"]["causal_delta"]["passed"])
        self.assertEqual(result["outcome"], "only_history_arm_clears_research_screen")
        # Removing independent-case support blocks a numerical improvement.
        for entry in entries:
            if entry["arm"] == "causal_delta" and entry["fold"] == "fold1":
                entry["development"]["learned"]["stationary"]["case_equal"]["cases"] = 1
        result = self.cli.research_screen(entries, args)
        self.assertEqual(result["outcome"], "neither_arm_clears_research_screen")


if __name__ == "__main__":
    unittest.main(verbosity=2)
