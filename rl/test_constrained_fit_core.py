"""Behavioral CPU checks for frozen fitting plans and causal WM contexts."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

import constrained_fit_core as core
import world_model as wm


torch.set_num_threads(2)


class Analytic(torch.nn.Module):
    def __init__(self, mode="none", scale=.01):
        super().__init__()
        self.mode = mode
        self.scale = torch.nn.Parameter(torch.tensor(float(scale)))

    def step(self, state, action, context):
        delta = torch.zeros_like(state)
        xyz = self.scale * action[:, :3]
        if self.mode == "prev_action":
            xyz = xyz + self.scale * 2 * context[:, :3]
        elif self.mode == "state_delta":
            xyz = xyz + .5 * context[:, :3]
        delta[:, :3] = xyz
        delta[:, 7:10] = xyz * .5
        return state + delta


def fit_data(length=12, mode="none", cases=("train-a", "train-a", "val-b")):
    rng = np.random.default_rng(23)
    states, actions, following = [], [], []
    model = Analytic(mode)
    for eid in range(len(cases)):
        state = torch.zeros(1, 13)
        state[:, 10:13] = 1
        context = torch.zeros(1, 0 if mode == "none" else 7)
        for _ in range(length):
            action = torch.from_numpy(rng.uniform(-1, 1, (1, 7)).astype(np.float32))
            with torch.no_grad():
                nxt = model.step(state, action, context)
            states.append(state[0].numpy().copy())
            actions.append(action[0].numpy().copy())
            following.append(nxt[0].numpy().copy())
            if mode == "prev_action":
                context = action
            elif mode == "state_delta":
                context = (nxt-state)[:, core.DELTA_INDICES]
            state = nxt
    n = length * len(cases)
    done = np.zeros(n, bool)
    done[length-1::length] = True
    eids = np.repeat(np.arange(len(cases)), length)
    phase = np.tile(np.r_[np.zeros(2, dtype=np.int64), np.ones(1, dtype=np.int64),
                          np.full(length-3, 2, dtype=np.int64)], len(cases))
    train = np.flatnonzero(eids < len(cases)-1)
    val = np.flatnonzero(eids == len(cases)-1)
    return core.FitData(
        S=np.asarray(states), S2=np.asarray(following), A=np.asarray(actions),
        M=np.ones((n, 13), np.float32), state_masks=np.ones((n, 13), np.float32),
        next_masks=np.ones((n, 13), np.float32), D=done, eids=eids,
        row_cases=np.asarray(cases)[eids],
        episode_uids=np.asarray(["train-z", "train-a", "validation"][:len(cases)]),
        episode_success=np.zeros(len(cases), bool), phase=phase,
        train_rows=train, val_rows=val, identity="synthetic-identity", contract={},
        scheme_fp="synthetic-scheme", case_plan_sha256="synthetic-plan",
        source_hashes={"data_sha256": "synthetic-sha"})


class CausalContextTests(unittest.TestCase):
    def test_action_context_resets_at_episode_done_and_broken_chain(self):
        data = fit_data(mode="prev_action")
        actual = core.context_features(data, "prev_action")
        np.testing.assert_array_equal(actual[[0, 12, 24]], 0)
        np.testing.assert_allclose(actual[1], data.A[0])
        data.D[0] = True
        self.assertTrue((core.context_features(data, "prev_action")[1] == 0).all())
        data.D[0] = False
        data.S2[0, 0] += 1
        self.assertTrue((core.context_features(data, "prev_action")[1] == 0).all())

    def test_state_delta_is_masked_difference_and_never_angle_or_goal(self):
        data = fit_data(mode="state_delta")
        ctx = core.context_features(data, "state_delta")
        expected = (data.S[1]-data.S[0])[list(core.DELTA_INDICES)]
        np.testing.assert_allclose(ctx[1], expected)
        data.state_masks[0, 0] = 0
        self.assertEqual(core.context_features(data, "state_delta")[1, 0], 0)
        # Orientation and anchor fields are not state-delta features.
        before = core.context_features(data, "state_delta").copy()
        data.S[:, 3:6] += 7
        data.S2[:, 3:6] += 7
        data.S[:, 10:13] += 8
        data.S2[:, 10:13] += 8
        np.testing.assert_allclose(core.context_features(data, "state_delta"), before)
        self.assertEqual(core.context_features(data, "none").shape, (36, 0))

    def test_future_true_state_poison_does_not_change_open_loop(self):
        for mode in core.CONTEXT_MODES:
            with self.subTest(mode=mode):
                model = Analytic(mode)
                states = torch.randn(2, 8, 13)
                actions = torch.randn(2, 8, 7)
                context = torch.randn(2, 0 if mode == "none" else 7)
                original = core.rollout_tensors(model, states, actions, context, mode)
                poisoned = states.clone()
                poisoned[:, 1:] = float("nan")
                actual = core.rollout_tensors(model, poisoned, actions, context, mode)
                torch.testing.assert_close(actual, original)

    def test_state_delta_rollout_uses_own_predicted_increment_and_gradients(self):
        model = Analytic("state_delta", scale=.1)
        states = torch.zeros(1, 3, 13, requires_grad=True)
        actions = torch.zeros(1, 3, 7)
        actions[:, :, 0] = 1
        actions.requires_grad_()
        out = core.rollout_tensors(model, states, actions, torch.zeros(1, 7), "state_delta")
        torch.testing.assert_close(out[0, :, 0], torch.tensor([.1, .25, .425]))
        out[:, -1, 0].sum().backward()
        self.assertGreater(float(actions.grad[:, 0, 0].abs().sum()), 0)
        self.assertEqual(float(states.grad[:, 1:].abs().sum()), 0)
        self.assertGreater(float(model.scale.grad.abs()), 0)

    def test_action_history_updates_from_executed_sequence(self):
        model = Analytic("prev_action", scale=1)
        actions = torch.zeros(1, 3, 7)
        actions[0, :, 0] = torch.tensor([1., 2., 3.])
        out = core.rollout_tensors(model, torch.zeros(1, 13), actions,
                                   torch.zeros(1, 7), "prev_action")
        torch.testing.assert_close(out[0, :, 0], torch.tensor([1., 5., 12.]))

    def test_residual_anchor_is_fixed_and_context_shape_is_enforced(self):
        model = core.ContextResidual("state_delta", hidden=8, layers=1)
        states, actions, context = torch.randn(3, 13), torch.randn(3, 7), torch.randn(3, 7)
        delta = model(states, actions, context)
        torch.testing.assert_close(delta[:, 10:13], torch.zeros(3, 3))
        torch.testing.assert_close(model.step(states, actions, context)[:, 10:13], states[:, 10:13])
        with self.assertRaises(ValueError):
            model(states, actions, torch.empty(3, 0))


class PlanAndEvaluationTests(unittest.TestCase):
    def test_plan_is_deterministic_train_only_and_freezes_bounded_prefix(self):
        data = fit_data()
        plan = core.create_plan(data, max_steps=8)
        self.assertEqual(plan["episode_uid"], "train-a")  # lexical UID breaks equal lengths
        np.testing.assert_array_equal(core.validate_plan(data, plan), np.arange(12, 20))
        self.assertEqual(plan, core.create_plan(data, max_steps=8))
        # A recovery episode outranks a non-recovery one even when its UID sorts later.
        data.phase[12:24] = 0
        self.assertEqual(core.create_plan(data, 8)["episode_uid"], "train-z")
        with self.assertRaises(ValueError):
            core.create_plan(data, 129)

    def test_plan_rejects_validation_success_identity_and_subset_edits(self):
        data = fit_data()
        with self.assertRaises(ValueError):
            core.create_plan(data, 8, episode_uid="validation")
        data.episode_success[0] = True
        with self.assertRaises(ValueError):
            core.create_plan(data, 8, episode_uid="train-z")
        good = core.create_plan(data, 8)
        for key, value in (("data_identity", "other"), ("case_plan_sha256", "other"),
                           ("source_hashes", {}), ("case_uid", "val-b"),
                           ("fit_rows", list(range(13, 21)))):
            poisoned = deepcopy(good)
            poisoned[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                core.validate_plan(data, poisoned)

    def test_same_case_rollouts_cannot_cross_validation(self):
        data = fit_data(cases=("shared", "other", "shared"))
        with self.assertRaises(ValueError):
            core.create_plan(data, 8, episode_uid="train-z")

    def test_exact_analytic_dynamics_and_identical_baseline_windows(self):
        for mode in core.CONTEXT_MODES:
            data = fit_data(mode=mode)
            result = core.evaluate_model(Analytic(mode), data, np.arange(36), batch_size=4)
            for horizon, windows in (("H1", 36), ("H8", 15)):
                row = result[horizon]
                self.assertEqual(row["n_windows"], windows)
                self.assertEqual(row["learned"]["all"]["windows"], windows)
                self.assertEqual(row["persistence"]["all"]["windows"], windows)
                self.assertLess(row["learned"]["all"]["case_equal"]["eef_mm"], .0001)
                self.assertGreater(row["persistence"]["all"]["case_equal"]["eef_mm"], 0)
                json.dumps(row)  # output may be written by the CLI without custom conversion

    def test_windows_stop_at_missing_rows_and_empty_is_not_zero_error(self):
        data = fit_data()
        rows = np.r_[np.arange(5), np.arange(6, 36)]
        starts = core.eligible_starts(data, rows, 8)
        self.assertFalse((starts < 12).any())
        self.assertEqual(len(starts), 10)
        out = core.evaluate_model(Analytic(), data, np.arange(6), horizons=(8,))
        self.assertEqual(out["H8"]["n_windows"], 0)
        self.assertIsNone(out["H8"]["learned"]["all"]["case_equal"]["eef_mm"])

    def test_case_equal_rms_does_not_count_repeated_rollout_as_new_case(self):
        data = fit_data()
        # A one-transition sample for each of three episodes; the first two share case A.
        rows = np.asarray([0, 12, 24])
        data.S[rows] = 0
        data.S2[rows] = 0
        data.S2[rows, 0] = [.01, .01, .03]
        data.A[:] = 0
        out = core.evaluate_model(Analytic(scale=0), data, rows, horizons=(1,))
        case_rms = out["H1"]["learned"]["all"]["case_equal"]
        self.assertEqual(case_rms["cases"], 2)
        self.assertAlmostEqual(case_rms["eef_mm"], np.sqrt((10**2+30**2)/2), places=4)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="constrained_fit_")
        self.root = Path(self.temp.name)
        from test_wm_history_recovery import write_data
        self.path = self.root / "data.npz"
        self.arrays, reps = write_data(self.path)
        self.scheme = self.root / "scheme.json"
        self.scheme.write_text(json.dumps({"reps": reps.tolist(), "n_bins": 3, "horizon": 1}), encoding="utf-8")
        contract = wm.load_data_contract(self.path)
        self.plan = self.root / "case_plan.json"
        self.plan_dict = {"schema": "jevbot-recovery-case-plan-v1", "sealed_init_start": 40,
                          "task": "move", "state_contract": contract["state_contract"],
                          "scheme_fp": contract["scheme_fp"], "goal_spec": contract["goal_specs"]["move"],
                          "train": [{"case_uid": c, "init_idx": i+10, "seed": i} for i,c in enumerate(("a", "b"))],
                          "validation": [{"case_uid": c, "init_idx": i+12, "seed": i+2} for i,c in enumerate(("c", "d"))]}
        self.plan.write_text(json.dumps(self.plan_dict), encoding="utf-8")
        rows = wm.row_case_uids(self.arrays)
        tr, val, split = wm.split_from_case_plan(self.plan, rows, contract)
        sha = hashlib.sha256(self.plan.read_bytes()).hexdigest()
        self.checkpoint = {"data_identity": wm.data_fingerprint(self.path), "data_contract": contract,
                           "config": {"scheme_fp": contract["scheme_fp"]},
                           "case_plan_sha256": sha, "split": split,
                           "train_idx": torch.from_numpy(tr), "val_idx": torch.from_numpy(val)}
        self.ck = self.root / "reference.pt"
        torch.save(self.checkpoint, self.ck)

    def tearDown(self):
        self.temp.cleanup()

    def load(self):
        return core.load_fit_data(self.path, self.scheme, self.plan, self.ck)

    def test_loader_preserves_frozen_cases_and_restricted_checkpoint_loading(self):
        with mock.patch.object(torch, "load", wraps=torch.load) as load:
            data = self.load()
        self.assertTrue(load.call_args.kwargs["weights_only"])
        self.assertFalse(set(data.row_cases[data.train_rows]) & set(data.row_cases[data.val_rows]))
        self.assertEqual(len(data.train_rows), 48)
        self.assertEqual(data.A.dtype, np.float32)
        self.assertEqual(len(data.source_hashes["data_sha256"]), 64)

    def test_loader_rejects_edited_data_or_reference_split(self):
        self.arrays["states"][0, 0] += 1
        np.savez_compressed(self.path, **self.arrays)
        with self.assertRaisesRegex(ValueError, "exact dataset"):
            self.load()
        self.arrays["states"][0, 0] -= 1
        np.savez_compressed(self.path, **self.arrays)
        self.checkpoint["data_identity"] = wm.data_fingerprint(self.path)
        self.checkpoint["train_idx"] = self.checkpoint["train_idx"][:-1]
        torch.save(self.checkpoint, self.ck)
        with self.assertRaisesRegex(ValueError, "indices differ"):
            self.load()

    def test_loader_rejects_relabelled_sealed_boundary_and_calibration_leak(self):
        self.plan_dict["sealed_init_start"] = 100
        self.plan_dict["train"][0]["init_idx"] = 45
        self.plan.write_text(json.dumps(self.plan_dict), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "sealed init"):
            self.load()
        # Restore the exact plan and inject a calibration case into validation.
        self.plan_dict["sealed_init_start"] = 40
        self.plan_dict["train"][0]["init_idx"] = 10
        self.plan.write_text(json.dumps(self.plan_dict), encoding="utf-8")
        self.arrays["calibration_episode_uids"] = np.asarray(["c"])
        np.savez_compressed(self.path, **self.arrays)
        self.checkpoint["data_identity"] = wm.data_fingerprint(self.path)
        torch.save(self.checkpoint, self.ck)
        with self.assertRaisesRegex(ValueError, "Calibration"):
            self.load()


if __name__ == "__main__":
    unittest.main(verbosity=2)
