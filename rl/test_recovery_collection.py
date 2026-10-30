"""Offline integration checks for repeat-case recovery collection and frozen splits."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
import torch

import collect_transitions as collect
from action_context import action_features, previous_action_features
from make_recovery_plan import make_plan
from recovery_collection import bounded_translation_perturbation
from test_collection_contract import FakeEnv, SPEC
from world_model import data_fingerprint, load_data_contract, load_scheme, scheme_fingerprint
from world_state_contract import STATE_CONTRACT


class RecoveryEnv(FakeEnv):
    def step(self, action):
        self.actions.append(np.asarray(action))
        self.t += 1
        return {}, 0., self.t == 6, {"success": False, "truncated": self.t == 6}


class RecordingHead(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.placeholder = torch.nn.Parameter(torch.zeros(()))
        self.inputs = []

    def forward(self, s):
        self.inputs.append(s.detach().cpu().numpy().copy())
        a, g = torch.zeros(len(s), 6, 3), torch.zeros(len(s), 3)
        a[..., 1] = 10
        g[..., 1] = 10
        return a, g


class RecoveryTests(unittest.TestCase):
    def setup_files(self, root):
        (root / "task.bddl").write_text("one frozen BDDL")
        scheme = root / "scheme.json"
        scheme.write_text(json.dumps({"horizon": 8, "n_bins": 3, "reps": [[-.1, 0, .1]] * 6}))
        base = ["collect", "--scheme", str(scheme), "--bddl-dir", str(root), "--tasks", "task",
                "--init-dir", str(root), "--goal-offset", "0", "0", "0"]
        data = root / "reference.npz"
        with patch.object(collect, "LiberoRLEnv", RecoveryEnv), patch.object(sys, "argv", base +
                          ["--random", "--episodes", "2", "--out", str(data)]), \
                contextlib.redirect_stdout(io.StringIO()):
            collect.main()
        model = root / "reference.pt"
        torch.save({"data_identity": data_fingerprint(data), "data_contract": load_data_contract(data),
                    "train_idx": np.arange(6).tolist(), "val_idx": np.arange(6, 12).tolist()}, model)
        plan = make_plan(data, data.with_suffix(".meta.json"), model)
        path = root / "plan.json"
        path.write_text(json.dumps(plan))
        return base, scheme, path, plan

    def test_physical_context_is_shifted_once_and_reset(self):
        actions = np.array([[2, 1, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 0], [2, 2, 2, 1, 1, 1, 2]])
        reps = np.tile([-.1, 0., .1], (6, 1))
        prev = previous_action_features(actions, np.array([0, 0, 1]), reps, 8)
        np.testing.assert_array_equal(prev[0], np.zeros(7))
        np.testing.assert_allclose(prev[1], action_features(actions[0], reps, 8))
        np.testing.assert_array_equal(prev[2], np.zeros(7))
        self.assertAlmostEqual(float(prev[1, 0]), .1/8)
        self.assertEqual(prev[1, 6], 1.)

    def test_burst_keeps_gripper_and_rotations(self):
        action = np.array([0, 32, 16, 11, 12, 13, 1])
        moved = bounded_translation_perturbation(action, 33, np.random.default_rng(4), 2)
        np.testing.assert_array_equal(moved[3:], action[3:])
        self.assertTrue(((moved[:3] >= 0) & (moved[:3] < 33)).all())
        self.assertTrue((np.abs(moved[:3] - action[:3]) <= 2).all())

    def test_repeated_case_is_not_new_holdout_and_history_uses_executed_burst(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, scheme, path, plan = self.setup_files(root)
            head = RecordingHead()
            reps, _, horizon = load_scheme(scheme)
            meta = {"state_contract": STATE_CONTRACT, "task": "task", "goal_spec": SPEC,
                    "scheme_fp": scheme_fingerprint(reps, horizon), "history_mode": "prev_action"}
            model = root / "head.pt"; model.write_bytes(b"fixture weights")
            out = root / "recovery.npz"
            args = base + ["--head", str(model), "--case-plan", str(path), "--collection-split", "train",
                           "--episodes-per-init", "2", "--perturb-at", "1", "--perturb-steps", "2",
                           "--perturb-max-bin-offset", "1", "--out", str(out)]
            with patch.object(collect, "LiberoRLEnv", RecoveryEnv), patch.object(sys, "argv", args), \
                    patch("mbrl_jev.load_policy_head", return_value=(head, meta)), \
                    contextlib.redirect_stdout(io.StringIO()):
                collect.main()
            with np.load(out) as d:
                self.assertEqual(len(set(d["case_uids"])), 1)
                self.assertEqual(len(set(d["episode_uids"])), 2)
                self.assertNotIn(str(d["case_uids"][0]), {x['case_uid'] for x in plan['validation']})
                np.testing.assert_array_equal(d["collection_phase"], np.tile([0, 1, 1, 2, 2, 2], 2))
                expected = previous_action_features(d["actions"], d["episode_ids"], reps, horizon)
                observed = np.concatenate(head.inputs, axis=0)[:, 13:]
                np.testing.assert_allclose(observed, expected)
                self.assertTrue((d["actions"][d["collection_phase"] == 1, 3:] == 1).all())
                self.assertFalse(d["episode_success"].any(), "No synthetic success label is allowed")

    def test_plan_rejects_case_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _, _, _, _ = self.setup_files(root)
            model = root / "reference.pt"
            ck = torch.load(model, weights_only=True)
            ck['val_idx'] = ck['train_idx']
            torch.save(ck, model)
            with self.assertRaisesRegex(ValueError, "leaks"):
                make_plan(root/'reference.npz', root/'reference.meta.json', model)

    def test_zero_episodes_and_mixed_exploration_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base, _, path, _ = self.setup_files(root)
            trials = [base + ['--random', '--episodes', '0', '--out', str(root/'zero.npz')],
                      base + ['--head', str(root/'unused.pt'), '--case-plan', str(path),
                              '--collection-split', 'train', '--perturb-at', '1', '--epsilon', '.1',
                              '--out', str(root/'mixed.npz')]]
            for args in trials:
                with patch.object(sys, 'argv', args), contextlib.redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as exc:
                        collect.main()
                    self.assertEqual(exc.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
