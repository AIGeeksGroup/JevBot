#!/usr/bin/env python3
"""BPTT algorithm checks with known dynamics; no simulator, downloads or pytest.

    python rl/test_bptt_policy.py

The main regression runs the real train() loop with BC and critic disabled, then
checks greedy deployed actions on previously unseen states against true dynamics.
This validates optimization, not only the existence of a gradient. It is not
evidence that a learned LIBERO contact model is accurate.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

import mbrl_jev as mbrl
import world_model as world


TASK = "toy_move_to_anchor"
SPEC = {"predicate": "on", "object": "block", "target": "support",
        "target_kind": "object", "goal_offset": [0.0, 0.0, 0.0]}


class ExactEnsemble(nn.Module):
    """Three agreeing analytic members; a single action moves object x by 4 cm."""

    n_models = 3

    def forward(self, s, a):
        basis = torch.zeros(13, dtype=s.dtype, device=s.device)
        basis[7] = 0.04
        delta = a[:, :1] * basis
        return delta[:, None, :].expand(-1, self.n_models, -1)

    def step(self, s, a, member=None, requires_grad=False):
        return s + self(s, a).mean(1)


def arguments(**kw):
    base = dict(hidden=32, layers=2, lr=0.01, batch_size=64, device="cpu", seed=3,
                tau=0.7, action_mode="hard_ste", gamma=0.99, success_eps=0.04,
                success_bonus=0.0, success_temp=0.01, bootstrap=False, vf_coef=0.0,
                bc_coef=0.0, max_grad_norm=1.0, min_ret_std=0.01,
                sens_threshold=0.001, uncertainty_coef=1.0, model_mode="sample",
                allow_legacy_data=False, report=None, log_every=100, save_every=0,
                init=None, data=None, scheme=None, world_model=None, out=None,
                # Torch CPU kernels differ slightly between CUDA and ROCm
                # distributions.  Keep the strict 4 cm endpoint criterion and
                # give this analytic regression modest optimization headroom.
                # The real pilot still runs 1000 steps.
                steps=300, horizon=4, epochs=2)
    base.update(kw)
    return argparse.Namespace(**base)


def fixture(directory):
    reps = np.tile(np.array([-1.0, 0.0, 1.0]), (6, 1))
    fp = world.scheme_fingerprint(reps, 1)
    scheme = directory / "scheme.json"
    scheme.write_text(json.dumps({"n_bins": 3, "horizon": 1, "reps": reps.tolist()}),
                      encoding="utf-8")
    rng = np.random.default_rng(7)
    n = 320
    states = np.full((n, 13), 0.5, np.float32)
    states[:, 7] = rng.uniform(0.27, 0.73, n)
    actions = np.ones((n, 7), np.int64)
    data = directory / "data.npz"
    np.savez_compressed(data, states=states, next_states=states.copy(), actions=actions,
                        rewards=np.zeros(n, np.float32), dones=np.zeros(n, bool),
                        successes=np.zeros(n, bool), state_masks=np.ones_like(states),
                        next_state_masks=np.ones_like(states), episode_ids=np.repeat(np.arange(16), 20),
                        episode_uids=np.array([f"analytic_case_{i}" for i in range(16)]),
                        task_ids=np.zeros(n, np.int64), tasks=np.array([TASK]),
                        state_contract=np.str_(mbrl.STATE_CONTRACT), schema_version=np.int64(3),
                        goal_specs_json=np.str_(json.dumps({TASK: SPEC})), scheme_fp=np.str_(fp),
                        data_source=np.str_("analytic_test"))
    wm = directory / "wm.pt"
    torch.save({"config": {"scheme_fp": fp}, "data_identity": world.data_fingerprint(data),
                "data_contract": world.load_data_contract(data),
                "train_idx": torch.arange(240), "val_idx": torch.arange(240, n)}, wm)
    return data, scheme, wm, reps, fp


def greedy_distance(head, states, reps, steps=4):
    s = states.clone()
    dynamics = ExactEnsemble()
    with torch.no_grad():
        for _ in range(steps):
            axes, grip = head(s)
            idx = torch.cat([axes.argmax(-1), grip.argmax(-1, keepdim=True)], -1).numpy()
            action = torch.from_numpy(world.normalize_action(idx, reps, 1))
            s = dynamics.step(s, action)
    return float(torch.linalg.vector_norm(s[:, 7:10] - s[:, 10:13], dim=-1).mean())


class PolicyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_previous_action_context_resets_at_episode_boundaries(self):
        reps = np.tile(np.array([-2.0, 0.0, 2.0]), (6, 1))
        actions = np.array([[0, 1, 2, 0, 1, 2, 1],
                            [2, 2, 2, 2, 2, 2, 0],
                            [1, 1, 1, 1, 1, 1, 2]], np.int64)
        context = mbrl.previous_action_features(actions, np.array([3, 3, 4]), reps, 2)
        np.testing.assert_array_equal(context[0], np.zeros(7))
        np.testing.assert_allclose(context[1, :6], [-1., 0., 1., -1., 0., 1.])
        self.assertEqual(context[1, 6], 1.0)
        np.testing.assert_array_equal(context[2], np.zeros(7))

    def test_real_training_improves_greedy_true_dynamics(self):
        with tempfile.TemporaryDirectory(prefix="jev_bptt_") as tmp:
            td = Path(tmp)
            data, scheme, wm, reps, fp = fixture(td)
            args = arguments(data=str(data), scheme=str(scheme), world_model=str(wm),
                             out=str(td / "policy.pt"))
            torch.manual_seed(args.seed)
            initial = mbrl.PolicyHead(n_bins=3, hidden=args.hidden, layers=args.layers)
            meta = {"scheme_fp": fp, "state_contract": mbrl.STATE_CONTRACT,
                    "task": TASK, "goal_spec": SPEC}
            init = td / "initial.pt"
            torch.save({"state_dict": initial.state_dict(),
                        "config": {"n_bins": 3, "hidden": args.hidden, "layers": args.layers},
                        "meta": meta}, init)
            args.init = str(init)
            # None of these probe states is loaded by the train() loop.
            probe = torch.full((512, 13), 0.5)
            probe[:, 7] = torch.linspace(0.27, 0.73, len(probe))
            before = greedy_distance(initial, probe, reps)
            with patch.object(mbrl, "load_model", lambda _p, _d: ExactEnsemble()), \
                    contextlib.redirect_stdout(io.StringIO()):
                mbrl.train(args)
            trained, loaded_meta = mbrl.load_policy_head(td / "policy_final.pt")
            after = greedy_distance(trained, probe, reps)
            self.assertLess(after, before * 0.45, (before, after))
            self.assertLess(after, 0.04, (before, after))
            self.assertEqual(loaded_meta["goal_spec"], SPEC)
            report = json.loads((td / "policy_report.json").read_text(encoding="utf-8"))
            self.assertEqual([r["step"] for r in report["history"]], [1, 100, 200, 300])
            self.assertTrue(report["policy_grad"]["nonzero"])
            self.assertFalse(report["p1"]["pass"], "analytic gradients must not pass real P1")
            print(f"  greedy true-dynamics final distance: {before:.4f} -> {after:.4f} m")

    def test_no_reward_farming_just_outside_threshold(self):
        state = torch.zeros(1, 13)
        state[:, 7] = 0.051
        previous = torch.tensor([0.051])
        extra = 0.0
        for k in range(100):
            reward, previous = mbrl.shaped_reward(state, prev_dist=previous, gamma=0.99)
            extra += 0.99 ** k * float(reward + previous)
        self.assertLessEqual(extra, 1e-6, "hovering outside epsilon must not yield repeated bonus")
        # Differentiated potential differences must telescope, including prev_dist's graph.
        x = torch.tensor([0.08, 0.07, 0.06, 0.055], requires_grad=True)
        prior, shaped = torch.tensor([0.1]), torch.zeros(1)
        for k in range(len(x)):
            st = torch.zeros(1, 13)
            st[:, 7] = x[k]
            reward, dist = mbrl.shaped_reward(st, prev_dist=prior, gamma=0.99)
            shaped = shaped + 0.99 ** k * (reward + dist)
            prior = dist
        grad = torch.autograd.grad(shaped, x)[0]
        self.assertLess(float(grad[:-1].abs().max()), 1e-5)

    def test_uncertainty_has_a_conservative_action_gradient(self):
        class Disagreeing(ExactEnsemble):
            def forward(self, s, a):
                delta = super().forward(s, a)
                signs = torch.tensor([-1., 0., 1.]).view(1, 3, 1)
                return delta * signs

        action = torch.ones(8, 7, requires_grad=True)
        _, uncertainty = mbrl.model_step_and_uncertainty(Disagreeing(), torch.zeros(8, 13), action)
        grad = torch.autograd.grad(uncertainty.sum(), action)[0]
        self.assertGreater(float(uncertainty.mean().detach()), 0.01)
        self.assertTrue((grad[:, 0] > 0).all(), "minimizing penalty must reduce unsupported action magnitude")
        self.assertTrue(torch.isfinite(grad).all())

    def test_init_scheme_and_data_identity_are_enforced(self):
        with tempfile.TemporaryDirectory(prefix="jev_contract_") as tmp:
            td = Path(tmp)
            data, scheme, wm, _reps, _fp = fixture(td)
            args = arguments(data=str(data), scheme=str(scheme), world_model=str(wm),
                             out=str(td / "policy.pt"), steps=1)
            head = mbrl.PolicyHead(n_bins=3, hidden=32, layers=2)
            init = td / "bad_init.pt"
            torch.save({"state_dict": head.state_dict(),
                        "config": {"n_bins": 3, "hidden": 32, "layers": 2},
                        "meta": {"scheme_fp": "wrong"}}, init)
            args.init = str(init)
            with patch.object(mbrl, "load_model", lambda _p, _d: ExactEnsemble()):
                with self.assertRaisesRegex(SystemExit, "scheme_fp"):
                    mbrl.train(args)
            ck = torch.load(wm, map_location="cpu")
            ck["data_identity"] = "wrong"
            with self.assertRaisesRegex(SystemExit, "指纹"):
                mbrl.model_training_rows(ck, data, 320)
            ck["data_identity"] = world.data_fingerprint(data)
            ck["val_idx"] = torch.tensor([0, 1])
            with self.assertRaisesRegex(SystemExit, "重叠"):
                mbrl.model_training_rows(ck, data, 320)

    def test_contract_masks_and_bootstrap_fail_explicitly(self):
        with self.assertRaisesRegex(SystemExit, "state_contract"):
            mbrl.training_contract({"states": np.zeros((2, 13))})
        with self.assertRaisesRegex(SystemExit, "state_masks"):
            mbrl.valid_reward_rows(None, np.array([0]))
        with self.assertRaisesRegex(SystemExit, "整数"):
            mbrl.check_actions(np.full((2, 7), 0.5), 3)
        with tempfile.TemporaryDirectory(prefix="jev_bootstrap_") as tmp:
            td = Path(tmp)
            data, scheme, wm, _reps, _fp = fixture(td)
            args = arguments(data=str(data), scheme=str(scheme), world_model=str(wm),
                             out=str(td / "policy.pt"), bootstrap=True)
            with self.assertRaisesRegex(SystemExit, "bootstrap"):
                mbrl.train(args)

    def test_eval_uses_distinct_inits_and_rejects_exposed_uid(self):
        class FakeEnv:
            def __init__(self, **kw):
                self.bddl_files_dir = kw["bddl_files_dir"]
                self.init_dir = kw["init_dir"]

            def set_init_state(self, _state, apply_now=False):
                pass

            def reset(self, _task, seed=None):
                return {}

            def world_state_goal_spec(self):
                return SPEC.copy()

            def world_state(self):
                return np.full(13, 0.5), np.ones(13)

            def step(self, action):
                assert action.shape == (7,)
                return {}, 1., True, {"success": True, "truncated": False}

            def close(self):
                pass

        with tempfile.TemporaryDirectory(prefix="jev_eval_cases_") as tmp:
            td = Path(tmp)
            _data, scheme, _wm, _reps, fp = fixture(td)
            bddl = td / (TASK + ".bddl")
            bddl.write_text("analytic test BDDL identity", encoding="utf-8")
            inits = [np.array([0.0]), np.array([1.0])]
            exposed = mbrl.episode_uid(bddl.read_bytes(), inits[0], 0, SPEC)
            head = mbrl.PolicyHead(n_bins=3, hidden=32, layers=2)
            path = td / "head.pt"
            torch.save({"state_dict": head.state_dict(),
                        "config": {"n_bins": 3, "hidden": 32, "layers": 2},
                        "meta": {"scheme_fp": fp, "state_contract": mbrl.STATE_CONTRACT,
                                 "task": TASK, "goal_spec": SPEC, "train_episode_uids": [exposed]}}, path)
            args = argparse.Namespace(head=str(path), scheme=str(scheme), bddl_dir=str(td),
                                      device="cpu", tasks=[TASK], init_dir=str(td),
                                      goal_offset=[0., 0., 0.], seed=0, episodes=1,
                                      episodes_per_task=None, max_steps=1, out=str(td / "eval.json"),
                                      init_offset=1, allow_legacy_data=False)
            mocks = {"env_libero": types.SimpleNamespace(LiberoRLEnv=FakeEnv),
                     "eval_vla": types.SimpleNamespace(resolve_task_inits=lambda _e, _t: ("inits", inits))}
            with patch.dict(sys.modules, mocks), contextlib.redirect_stdout(io.StringIO()):
                mbrl.evaluate(args)
                report = json.loads((td / "eval.json").read_text(encoding="utf-8"))
                self.assertEqual(report["details"][0]["init_idx"], 1)
                self.assertTrue(report["case_disjoint_verified"])
                args.init_offset = 0
                with self.assertRaisesRegex(SystemExit, "训练或验证"):
                    mbrl.evaluate(args)
                args.init_offset = 2
                with self.assertRaisesRegex(SystemExit, "独立初态"):
                    mbrl.evaluate(args)


if __name__ == "__main__":
    unittest.main(verbosity=2)
