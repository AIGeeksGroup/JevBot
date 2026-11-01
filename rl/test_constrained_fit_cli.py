"""Bounded CPU integration checks for the constrained-fit command line.

No LIBERO, credentials or network are used. Fixtures and synthetic fits live in
temporary directories; passing these checks does not establish real-world P1.
Run: python rl/test_constrained_fit_cli.py
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback
import types
import unittest
from unittest import mock

import numpy as np
import torch

import constrained_fit as cli
import world_model as wm
from test_wm_history_recovery import write_data


class RecordingLogger:
    def __init__(self):
        self.rows = []
        self.finished = None

    def log(self, values, step):
        self.rows.append({"step": step, **values})

    def finish(self, report, checkpoint):
        self.finished = (report, checkpoint)


class ConstrainedFitCLITests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="jevbot_cf_cli_")
        self.root = Path(self.temp.name)
        self.data_path = self.root / "merged.npz"
        data, reps = write_data(self.data_path,
                                cases=("fit_case", "fit_case", "other_train_case", "val_case"),
                                seed=51, length=12)
        self.reps = reps
        # Use realistic string identities while keeping this explicitly synthetic.
        data["case_uids"] = np.asarray([hashlib.sha256(str(c).encode()).hexdigest()
                                       for c in data["case_uids"]])
        data["episode_uids"] = np.asarray([hashlib.sha256(f"rollout-{i}".encode()).hexdigest()
                                          for i in range(4)])
        np.savez_compressed(self.data_path, **data)
        self.arrays = data
        self.scheme = self.root / "scheme.json"
        self.scheme.write_text(json.dumps({"n_bins": 3, "horizon": 1, "reps": reps.tolist()}), encoding="utf-8")
        contract = wm.load_data_contract(self.data_path)
        self.case_plan = self.root / "case_plan.json"
        frozen = {"schema": "jevbot-recovery-case-plan-v1", "task": "move",
                  "state_contract": contract["state_contract"], "scheme_fp": contract["scheme_fp"],
                  "goal_spec": contract["goal_specs"]["move"], "sealed_init_start": 40,
                  "train": [{"case_uid": str(data["case_uids"][i]), "init_idx": 10 + i, "seed": i}
                            for i in (0, 2)],
                  "validation": [{"case_uid": str(data["case_uids"][3]), "init_idx": 13, "seed": 3}]}
        self.case_plan.write_text(json.dumps(frozen), encoding="utf-8")
        plan_hash = hashlib.sha256(self.case_plan.read_bytes()).hexdigest()
        train = np.flatnonzero(data["episode_ids"] < 3)
        val = np.flatnonzero(data["episode_ids"] == 3)
        reference = wm.ResidualEnsemble(hidden=8, layers=1, n_models=1)
        self.reference = self.root / "reference.pt"
        torch.save({"state_dict": reference.state_dict(),
                    "config": {"hidden": 8, "layers": 1, "n_models": 1, "scheme_fp": contract["scheme_fp"]},
                    "data_identity": wm.data_fingerprint(self.data_path), "data_contract": contract,
                    "case_plan_sha256": plan_hash,
                    "split": {"by": "case", "case_plan_sha256": plan_hash},
                    "train_idx": torch.from_numpy(train), "val_idx": torch.from_numpy(val)}, self.reference)
        self.fit_plan = self.root / "fit_plan.json"
        self.episode_uid = str(data["episode_uids"][0])

    def tearDown(self):
        self.temp.cleanup()

    def common(self):
        return ["--data", str(self.data_path), "--scheme", str(self.scheme),
                "--case-plan", str(self.case_plan), "--reference-checkpoint", str(self.reference)]

    def run_args(self, out=None):
        return ["run", *self.common(), "--plan", str(self.fit_plan),
                "--out-dir", str(out or self.root / "run"),
                "--contexts", "none", "prev_action", "state_delta", "--seeds", "0",
                "--steps", "3", "--batch-size", "4", "--hidden", "8", "--layers", "1",
                "--lr", "0.001", "--rollout-coef", "1", "--position-weight", "10",
                "--eval-every", "1", "--device", "cpu", "--threads", "1"]

    def invoke(self, args):
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return cli.main(args)

    def create_plan(self):
        self.assertEqual(self.invoke(["plan", *self.common(), "--episode-uid", self.episode_uid,
                                     "--max-steps", "10", "--out", str(self.fit_plan)]), 0)
        return json.loads(self.fit_plan.read_text(encoding="utf-8"))

    def assert_rejected_before_training(self, args):
        with mock.patch.object(cli, "train_variant", side_effect=AssertionError("training must not start")) as train:
            with self.assertRaises(SystemExit) as caught:
                self.invoke(args)
            self.assertEqual(caught.exception.code, 2)
            train.assert_not_called()

    def test_script_entry_requires_public_artifact_arguments(self):
        result = subprocess.run([sys.executable, str(Path(cli.__file__)), "run"],
                                capture_output=True, text=True, encoding="utf-8", errors="replace",
                                timeout=30)
        self.assertEqual(result.returncode, 2)
        self.assertIn("--data", result.stderr)
        self.assertIn("--plan", result.stderr)

    def test_existing_plan_and_output_directories_are_not_overwritten(self):
        self.fit_plan.write_text("existing-plan-sentinel", encoding="utf-8")
        self.assert_rejected_before_training(["plan", *self.common(), "--out", str(self.fit_plan)])
        self.assertEqual(self.fit_plan.read_text(encoding="utf-8"), "existing-plan-sentinel")
        self.fit_plan.unlink()
        self.create_plan()
        for name, with_sentinel in (("empty", False), ("existing", True)):
            with self.subTest(directory=name):
                folder = self.root / name
                folder.mkdir()
                if with_sentinel:
                    (folder / "keep.txt").write_text("preserve me", encoding="utf-8")
                self.assert_rejected_before_training(self.run_args(folder))
                self.assertFalse((folder / "summary.json").exists())
                if with_sentinel:
                    self.assertEqual((folder / "keep.txt").read_text(), "preserve me")

    def test_invalid_budget_or_context_is_rejected_before_data_loading(self):
        for flag, value in (("--steps", "0"), ("--batch-size", "0"), ("--hidden", "0"),
                            ("--layers", "0"), ("--threads", "0"), ("--eval-every", "0"),
                            ("--lr", "nan"), ("--lr", "0"), ("--position-weight", "0"),
                            ("--rollout-coef", "-1"), ("--seeds", "-1"),
                            ("--contexts", "unknown")):
            with self.subTest(flag=flag, value=value):
                with mock.patch.object(cli, "load_fit_data", side_effect=AssertionError("data must not load")) as load:
                    self.assert_rejected_before_training([*self.run_args(), flag, value])
                    load.assert_not_called()
        for extra in (["--contexts", "none", "none"], ["--seeds", "0", "0"],
                      ["--seeds", "0", "1", "2", "3"]):
            with self.subTest(extra=extra):
                self.assert_rejected_before_training([*self.run_args(), *extra])
        for maximum in ("0", "7", "301"):
            self.assert_rejected_before_training(["plan", *self.common(), "--max-steps", maximum,
                                                  "--out", str(self.fit_plan)])
        self.assertFalse((self.root / "run").exists())

    def test_stale_plan_and_reference_identity_fail_before_training(self):
        plan = self.create_plan()
        plan["data_identity"] = "changed-input"
        self.fit_plan.write_text(json.dumps(plan), encoding="utf-8")
        self.assert_rejected_before_training(self.run_args())
        self.assertFalse((self.root / "run").exists())
        self.fit_plan.unlink(); self.create_plan()
        changed = dict(self.arrays)
        changed["actions"] = changed["actions"].copy()
        changed["actions"][0, 0] = (changed["actions"][0, 0] + 1) % 3
        np.savez_compressed(self.data_path, **changed)
        self.assert_rejected_before_training(self.run_args())
        self.assertFalse((self.root / "run").exists())

    def test_three_context_cpu_run_writes_bounded_diagnostic_only_artifacts(self):
        plan = self.create_plan()
        self.assertEqual(plan["fit_row_count"], 10)
        self.assertEqual(plan["episode_uid"], self.episode_uid)
        self.assertEqual(self.invoke(self.run_args()), 0)
        output = self.root / "run"
        summary = json.loads((output / "summary.json").read_text(encoding="utf-8"))
        self.assertEqual(summary["schema"], "jevbot-constrained-fit-run-v1")
        self.assertEqual(summary["status"], "complete")
        self.assertTrue(summary["diagnostic_only"])
        self.assertFalse(summary["bptt_started"])
        self.assertEqual(summary["gate_status"], "not_evaluated")
        self.assertEqual({r["context"] for r in summary["results"]}, {"none", "prev_action", "state_delta"})
        self.assertEqual(len(summary["results"]), 3)
        for result in summary["results"]:
            with self.subTest(context=result["context"]):
                folder = output / f"{result['context']}-seed0"
                checkpoint = folder / "best.pt"
                ck = torch.load(checkpoint, map_location="cpu", weights_only=True)
                self.assertTrue(ck["diagnostic_only"])
                self.assertFalse(ck["bptt_started"])
                self.assertEqual(ck["gate_status"], "not_evaluated")
                self.assertNotIn("state_dict", ck)
                self.assertEqual(ck["selection_source"], "fit_rows_only")
                with self.assertRaises((KeyError, ValueError)):
                    wm.load_model(checkpoint, "cpu")
                history = [json.loads(line) for line in (folder / "history.jsonl").read_text().splitlines()]
                self.assertEqual([r["step"] for r in history], [0, 1, 2, 3, 4])
                training_history = history[:-1]
                self.assertTrue(all(np.isfinite(r["fit/objective"]) for r in training_history))
                self.assertEqual(result["history_rows"], len(history))
                self.assertEqual(history[-1]["diagnostic/status"], "complete")
                self.assertEqual(history[-1]["diagnostic/gate_evaluated"], 0)
                for split in ("fit", "other_train_cases", "validation"):
                    for axis in ("eef", "obj"):
                        self.assertEqual(history[-1][f"diagnostic/{split}_h8_{axis}_mm"],
                                         result[split]["H8"]["learned"]["all"]["case_equal"][axis + "_mm"])
                self.assertEqual(result["steps"], 3)
                self.assertEqual(result["best_step"], min(training_history, key=lambda r: r["fit/objective"])["step"])
                for split in ("fit", "other_train_cases", "validation"):
                    self.assertEqual(set(result[split]), {"H1", "H8"})
                    for horizon in ("H1", "H8"):
                        report = result[split][horizon]
                        self.assertIn("learned", report)
                        self.assertIn("persistence", report)
                        self.assertIsNotNone(report["learned"]["all"]["case_equal"]["eef_mm"])
                # The other rollout of the fitted physical case must not sneak
                # into the other-training-cases diagnostic split.
                others = result["other_train_cases"]["H1"]["learned"]["all"]["per_case"]
                self.assertNotIn(plan["case_uid"], others)
                csv_path = folder / "worst_windows.csv"
                self.assertTrue(csv_path.is_file())
                with csv_path.open(encoding="utf-8", newline="") as handle:
                    worst = list(csv.DictReader(handle))
                self.assertTrue(worst)
                expected_rows = {"fit": set(plan["fit_rows"]),
                                 "other_train_cases": set(np.flatnonzero(self.arrays["episode_ids"] == 2)),
                                 "validation": set(np.flatnonzero(self.arrays["episode_ids"] == 3))}
                physical = wm.normalize_action(self.arrays["actions"], self.reps, 1)
                for split in expected_rows:
                    for horizon in (1, 8):
                        name = f"worst_{split}_h{horizon}.npz"
                        with np.load(folder / name, allow_pickle=False) as loaded:
                            trace = {key: loaded[key] for key in loaded.files}
                        self.assertEqual(set(trace), {"starts", "initial_state", "initial_context", "actions",
                                                     "prediction", "truth", "masks", "phase",
                                                     "episode_uids", "case_uids"})
                        count = len(trace["starts"])
                        self.assertTrue(1 <= count <= 10)
                        indices = trace["starts"][:, None] + np.arange(horizon)[None, :]
                        self.assertTrue(set(indices.ravel()).issubset(expected_rows[split]))
                        self.assertEqual(trace["prediction"].shape, (count, horizon, 13))
                        self.assertEqual(trace["truth"].shape, (count, horizon, 13))
                        self.assertEqual(trace["initial_context"].shape, (count, 0 if result["context"] == "none" else 7))
                        self.assertTrue(np.array_equal(trace["initial_state"], self.arrays["states"][trace["starts"]]))
                        self.assertTrue(np.array_equal(trace["truth"], self.arrays["next_states"][indices]))
                        self.assertTrue(np.array_equal(trace["actions"], physical[indices]))
                        self.assertTrue(np.array_equal(trace["phase"], self.arrays["collection_phase"][indices]))
                        self.assertTrue(np.isfinite(trace["prediction"]).all())
                        selected = [row for row in worst if row["split"] == split and int(row["horizon"]) == horizon]
                        self.assertEqual(len(selected), count)
                        self.assertEqual({int(row["start_row"]) for row in selected}, set(trace["starts"]))
                        self.assertTrue(all(row["trace_file"] == name for row in selected))

    def test_fit_prefix_missing_observed_position_is_rejected_before_model_creation(self):
        plan = self.create_plan()
        for coordinate in (0, 8):
            with self.subTest(coordinate=coordinate):
                data = cli.load_fit_data(self.data_path, self.scheme, self.case_plan, self.reference)
                data.M[plan["fit_rows"][5], coordinate] = 0
                args = argparse.Namespace(device="cpu", hidden=8, layers=1, lr=.001, steps=1,
                                          batch_size=4, rollout_coef=1., position_weight=10., eval_every=1)
                folder = self.root / f"missing-mask-{coordinate}"
                folder.mkdir()
                with mock.patch.object(cli, "ContextResidual", side_effect=AssertionError("model must not be created")) as build:
                    with self.assertRaisesRegex(ValueError, "observed.*(EEF|Object)"):
                        cli.train_variant(data, plan, "none", 0, args, folder, RecordingLogger())
                    build.assert_not_called()
                self.assertFalse((folder / "best.pt").exists())

    def offline_progress(self, name):
        folder = self.root / name
        folder.mkdir()
        # Never import the real credential helper, even if offline initialization
        # regresses. Fake SDK objects below do not use network or credential files.
        credential_guard = types.ModuleType("wandb_credentials")
        credential_guard.configure_wandb = mock.Mock(side_effect=AssertionError("credentials must not be read"))
        with mock.patch.dict(sys.modules, {"wandb_credentials": credential_guard}):
            logger = cli.Progress(argparse.Namespace(wandb_project=None), folder, {})
        credential_guard.configure_wandb.assert_not_called()
        return logger, folder

    def final_report(self):
        result = {"learned": {"all": {"case_equal": {"eef_mm": 12.5, "obj_mm": 22.5}}}}
        return {"steps": 3, "best_step": 1,
                **{split: {"H1": result, "H8": result}
                   for split in ("fit", "other_train_cases", "validation")}}

    def fake_run(self):
        class Run:
            id = "fake-offline-sdk"
            url = "https://wandb.invalid/offline-fixture"
        run = Run()
        run.log = mock.Mock()
        run.log_artifact = mock.Mock()
        run.finish = mock.Mock()
        run.summary = {}
        return run

    def assert_sanitized(self, action):
        with self.assertRaises(RuntimeError) as caught:
            action()
        error = caught.exception
        self.assertTrue(error.__suppress_context__)
        self.assertNotIn("PRIVATE_SDK_DIAGNOSTIC", str(error))
        self.assertNotIn("PRIVATE_SDK_DIAGNOSTIC", "".join(traceback.format_exception(error)))

    def test_sdk_log_errors_are_sanitized_and_abort_cannot_mask_original_error(self):
        logger, folder = self.offline_progress("sdk-log")
        logger.run = self.fake_run()
        logger.run.log.side_effect = RuntimeError("PRIVATE_SDK_DIAGNOSTIC")
        logger.run.finish.side_effect = RuntimeError("PRIVATE_SDK_DIAGNOSTIC cleanup")
        try:
            self.assert_sanitized(lambda: logger.log({"fit/objective": 1.}, 0))
        finally:
            logger.abort()  # must swallow a second SDK exception while closing the local log
        self.assertTrue(logger.handle.closed)
        self.assertIsNone(logger.run)
        row = json.loads((folder / "history.jsonl").read_text())
        self.assertEqual(row["fit/objective"], 1.)

    def test_sdk_final_artifact_and_url_errors_are_sanitized(self):
        for stage in ("artifact", "url"):
            with self.subTest(stage=stage):
                logger, folder = self.offline_progress("sdk-finish-" + stage)
                logger.run = self.fake_run()
                if stage == "artifact":
                    logger.run.log_artifact.side_effect = RuntimeError("PRIVATE_SDK_DIAGNOSTIC artifact")
                    property_patch = contextlib.nullcontext()
                else:
                    property_patch = mock.patch.object(type(logger.run), "url",
                                                       new_callable=mock.PropertyMock,
                                                       side_effect=RuntimeError("PRIVATE_SDK_DIAGNOSTIC url"))
                sdk = types.ModuleType("wandb")
                sdk.Artifact = mock.Mock(return_value=types.SimpleNamespace(add_file=mock.Mock()))
                try:
                    with mock.patch.dict(sys.modules, {"wandb": sdk}), property_patch:
                        self.assert_sanitized(lambda: logger.finish(self.final_report(), folder / "best.pt"))
                finally:
                    logger.abort()
                self.assertTrue(logger.handle.closed)
                final = json.loads((folder / "history.jsonl").read_text())
                self.assertEqual(final["step"], 4)
                self.assertEqual(final["diagnostic/validation_h8_obj_mm"], 22.5)

    def test_validation_evaluation_happens_only_after_fit_only_best_selection(self):
        plan = self.create_plan()
        data = cli.load_fit_data(self.data_path, self.scheme, self.case_plan, self.reference)
        args = argparse.Namespace(device="cpu", hidden=8, layers=1, lr=.001, steps=3,
                                  batch_size=4, rollout_coef=1., position_weight=10., eval_every=1)
        folder = self.root / "instrumented"
        folder.mkdir()
        logger = RecordingLogger()
        checkpoint = folder / "best.pt"
        real_loss, real_eval = cli.loss_terms, cli.evaluate_model
        scores = iter((4., 1., 2., 3.))  # force best step 1, not the final optimizer step
        evaluated = []

        def fit_only_loss(*a, **kw):
            total, one, roll = real_loss(*a, **kw)
            if not torch.is_grad_enabled():
                total = total.new_tensor(next(scores))
            return total, one, roll

        def after_selection(model, current_data, rows, **kwargs):
            self.assertEqual([r["step"] for r in logger.rows], [0, 1, 2, 3])
            saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.assertEqual(saved["best_step"], 1)
            self.assertEqual(saved["selection_source"], "fit_rows_only")
            self.assertTrue(all(torch.equal(value.cpu(), saved["model_state_dict"][key])
                                for key, value in model.state_dict().items()))
            evaluated.append(np.asarray(rows).copy())
            result = real_eval(model, current_data, rows, **kwargs)
            if np.array_equal(np.asarray(rows), current_data.val_rows):
                result["H1"]["learned"]["all"]["case_equal"]["eef_mm"] = 1e25
            return result

        with mock.patch.object(cli, "loss_terms", side_effect=fit_only_loss), \
             mock.patch.object(cli, "evaluate_model", side_effect=after_selection), \
             contextlib.redirect_stdout(io.StringIO()):
            result = cli.train_variant(data, plan, "none", 0, args, folder, logger)
        self.assertEqual(len(evaluated), 3)
        self.assertTrue(np.array_equal(evaluated[-1], data.val_rows))
        self.assertEqual(result["best_step"], 1)
        self.assertEqual(result["best_fit_objective"], 1.)
        self.assertIsNotNone(logger.finished)
        self.assertEqual(result["validation"]["H1"]["learned"]["all"]["case_equal"]["eef_mm"], 1e25)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
