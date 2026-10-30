#!/usr/bin/env python3
"""History/causality regressions using analytic delayed dynamics, never LIBERO.

    python -B rl/test_bptt_history_context.py

The actor test uses a one-decision actuator delay: actions affect the next reward
only through the carried previous-action tensor. Detaching that history breaks
learning. BC and critic coefficients are zero, and performance is checked using
greedy bins in the known true dynamics on previously unseen states.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np
import torch

import mbrl_jev as mbrl
import world_model as world
from action_context import CONTEXT_CONTRACT, action_features, previous_action_features


TASK = "analytic_delayed_block"
SPEC = {"predicate": "on", "object": "block", "target": "support",
        "target_kind": "object", "goal_offset": [0., 0., 0.],
        "goal_representation": {"kind": "success_offset_prototypes_v1", "count": 5,
                                "offsets_m": [[0., 0., 0.], [.0001, 0., 0.], [-.0001, 0., 0.],
                                              [0., .0001, 0.], [0., -.0001, 0.]],
                                "source": "independent_official_success_terminals"}}


def exact_history_model(current_gain=0., previous_gain=0.06):
    """Encode exact linear inertia in real ResidualEnsemble weights via SiLU(x)-SiLU(-x)=x."""
    model = world.ResidualEnsemble(hidden=4, layers=1, n_models=2, history_mode="prev_action")
    with torch.no_grad():
        model.dim_mask[10:13] = 0
        for network in model.nets:
            first, last = network[0], network[-1]
            first.weight.zero_(); first.bias.zero_()
            last.weight.zero_(); last.bias.zero_()
            # WM input contract is [state13, previous7, current7].
            first.weight[0, 13] = 1.; first.weight[1, 13] = -1.
            first.weight[2, 20] = 1.; first.weight[3, 20] = -1.
            last.weight[7] = torch.tensor([previous_gain, -previous_gain,
                                          current_gain, -current_gain])
    return model.eval()


def fixture(directory):
    rng = np.random.default_rng(19)
    reps = np.tile(np.array([-2., 0., 2.]), (6, 1))
    horizon = 2  # physical action features divide reps exactly once
    fingerprint = world.scheme_fingerprint(reps, horizon)
    scheme = directory / "scheme.json"
    scheme.write_text(json.dumps({"n_bins": 3, "horizon": horizon, "reps": reps.tolist()}), encoding="utf-8")
    n_episode, length = 32, 8
    states, next_states, actions = [], [], []
    for _episode in range(n_episode):
        state = np.full(13, 0.5, np.float32)
        state[7] = rng.uniform(.25, .75)
        previous = np.zeros(7, np.float32)
        for _ in range(length):
            action = np.array([rng.integers(3)] + [1] * 5 + [2], np.int64)
            features = action_features(action, reps, horizon)
            nxt = state.copy()
            nxt[7] += .06 * previous[0]
            states.append(state); next_states.append(nxt); actions.append(action)
            state, previous = nxt, features
    states, next_states = np.stack(states), np.stack(next_states)
    n = len(states)
    data = directory / "data.npz"
    np.savez_compressed(data, states=states, next_states=next_states,
                        actions=np.stack(actions), rewards=np.zeros(n, np.float32),
                        dones=np.tile([False] * (length - 1) + [True], n_episode),
                        successes=np.zeros(n, bool), state_masks=np.ones_like(states),
                        next_state_masks=np.ones_like(states), task_ids=np.zeros(n, np.int64),
                        episode_ids=np.repeat(np.arange(n_episode), length),
                        episode_uids=np.array([f"rollout_{i}" for i in range(n_episode)]),
                        case_uids=np.array([f"physical_{i}" for i in range(n_episode)]),
                        episode_success=np.zeros(n_episode, bool), tasks=np.array([TASK]),
                        state_contract=np.str_(mbrl.STATE_CONTRACT), schema_version=np.int64(3),
                        scheme_fp=np.str_(fingerprint), goal_specs_json=np.str_(json.dumps({TASK: SPEC})),
                        data_source=np.str_("analytic_test"))
    model = exact_history_model()
    ck = {"state_dict": model.state_dict(),
          "config": {"hidden": 4, "layers": 1, "n_models": 2,
                     "dim_mask": model.dim_mask.tolist(), "state_dim": 13, "action_dim": 7,
                     "history_mode": "prev_action", "scheme_fp": fingerprint},
          "data_identity": world.data_fingerprint(data), "data_contract": world.load_data_contract(data),
          "train_idx": torch.arange(24 * length), "val_idx": torch.arange(24 * length, n),
          "split": {"by": "case"}}
    wm = directory / "wm.pt"
    torch.save(ck, wm)
    return data, scheme, wm, reps, horizon, fingerprint


def args_for(data, scheme, model, out, **extra):
    base = dict(data=str(data), scheme=str(scheme), world_model=str(model), out=str(out),
                init=None, hidden=None, layers=None, history_mode=None, device="cpu", seed=7,
                batch_size=64, lr=.006, steps=400, horizon=6, gamma=.99, tau=.8,
                action_mode="hard_ste", model_mode="sample", uncertainty_coef=1.,
                success_eps=.04, success_bonus=0., success_temp=.01, bootstrap=False,
                vf_coef=0., bc_coef=0., max_grad_norm=1., min_ret_std=.01,
                sens_threshold=.001, log_every=200, save_every=0, report=None,
                allow_legacy_data=False)
    base.update(extra)
    return argparse.Namespace(**base)


def save_initial(path, fingerprint, history="prev_action", hidden=64):
    torch.manual_seed(7)
    head = mbrl.PolicyHead(n_bins=3, hidden=hidden, layers=2,
                           state_dim=20 if history == "prev_action" else 13)
    torch.save({"state_dict": head.state_dict(),
                "config": {"n_bins": 3, "hidden": hidden, "layers": 2, "state_dim": head.state_dim},
                "meta": {"scheme_fp": fingerprint, "history_mode": history,
                         "action_context_contract": CONTEXT_CONTRACT,
                         "state_contract": mbrl.STATE_CONTRACT, "task": TASK, "goal_spec": SPEC}}, path)
    return head


def deployed_error(head, states, previous, reps, action_horizon, steps=6):
    state, history = states.clone(), previous.clone()
    with torch.no_grad():
        for _ in range(steps):
            ax, gr = head(mbrl.policy_inputs(state, history, "prev_action"))
            chosen = torch.cat([ax.argmax(-1), gr.argmax(-1, keepdim=True)], -1).numpy()
            action = torch.from_numpy(action_features(chosen, reps, action_horizon))
            # True delayed dynamics, independent of the network's learned WM.
            state[:, 7] += .06 * history[:, 0]
            history = action
    return float((state[:, 7] - state[:, 10]).abs().mean())


class HistoryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_context_is_strictly_past_and_resets_before_same_case_new_rollout(self):
        actions = np.array([[0] * 6 + [1], [2] * 6 + [0], [1] * 6 + [2], [0] * 6 + [0]])
        ids = np.array([0, 0, 1, 1])
        reps = np.tile(np.array([-2., 0., 2.]), (6, 1))
        original = previous_action_features(actions, ids, reps, 2)
        np.testing.assert_array_equal(original[0], np.zeros(7))
        np.testing.assert_array_equal(original[2], np.zeros(7))
        np.testing.assert_array_equal(original[1], action_features(actions[0], reps, 2))
        changed = actions.copy(); changed[1] = [1] * 6 + [2]
        altered = previous_action_features(changed, ids, reps, 2)
        np.testing.assert_array_equal(altered[1], original[1])
        # Current target cannot enter its own inputs, and next rollout cannot inherit it.
        np.testing.assert_array_equal(altered[2], np.zeros(7))
        np.testing.assert_array_equal(original[1, :6], -np.ones(6))
        self.assertEqual(original[1, 6], 1.)

    def test_exact_saved_model_requires_history_and_restores_dynamics(self):
        with tempfile.TemporaryDirectory(prefix="jev_history_wm_") as tmp:
            data, _scheme, path, reps, h, _fp = fixture(Path(tmp))
            restored = world.load_model(path, "cpu")
            archive = world.read_arrays(data)
            previous = torch.from_numpy(previous_action_features(archive["actions"], archive["episode_ids"], reps, h))
            state = torch.from_numpy(archive["states"])
            action = torch.from_numpy(action_features(archive["actions"], reps, h))
            prediction = restored.step(state, action, previous_action=previous)
            torch.testing.assert_close(prediction, torch.from_numpy(archive["next_states"]), atol=1e-7, rtol=1e-6)
            # Identical observable state and current action, distinct previous action -> distinct future.
            probe = torch.full((2, 13), .5)
            prior = torch.zeros(2, 7); prior[:, 0] = torch.tensor([-1., 1.])
            future = restored.step(probe, torch.zeros(2, 7), previous_action=prior)
            self.assertGreater(float(future[1, 7] - future[0, 7]), .11)
            with self.assertRaisesRegex(ValueError, "previous_action"):
                restored.step(probe, torch.zeros(2, 7))

    def test_ste_gradient_crosses_previous_executed_action(self):
        model = exact_history_model()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        state = torch.full((16, 13), .5)
        state[:, 7] = .3
        logits = torch.zeros(16, 6, 3, requires_grad=True)
        grip = torch.zeros(16, 3, requires_grad=True)
        reps = np.tile(np.array([-2., 0., 2.]), (6, 1))
        action = mbrl.soft_action(logits, grip, reps, 2, hard=True)
        # a_0 has zero current effect. It must influence s_2 through the prior-action path.
        first, _ = mbrl.model_step_and_uncertainty(model, state, action, previous_action=torch.zeros(16, 7))
        second, _ = mbrl.model_step_and_uncertainty(model, first, torch.zeros_like(action), previous_action=action)
        objective = mbrl.goal_distance(second).mean()
        gradient = torch.autograd.grad(objective, logits)[0]
        self.assertGreater(float(gradient.abs().sum()), .001)
        self.assertTrue(torch.isfinite(gradient).all())

    def test_member_selection_and_uncertainty_both_use_history(self):
        model = exact_history_model()
        with torch.no_grad():
            model.nets[1][-1].weight[7] *= 2
        prior = torch.zeros(2, 7, requires_grad=True)
        prior.data[:, 0] = 1
        state = torch.full((2, 13), .5)
        predicted, uncertainty = mbrl.model_step_and_uncertainty(
            model, state, torch.zeros(2, 7), members=torch.tensor([0, 1]), previous_action=prior)
        torch.testing.assert_close(predicted[:, 7], torch.tensor([.56, .62]), atol=1e-7, rtol=1e-6)
        self.assertTrue((uncertainty > .029).all())
        gradient = torch.autograd.grad(predicted[:, 7].sum() + uncertainty.sum(), prior)[0]
        self.assertTrue((gradient[:, 0] > .05).all())

    def test_actual_actor_training_inherits_20d_and_improves_true_greedy_control(self):
        with tempfile.TemporaryDirectory(prefix="jev_history_actor_") as tmp:
            td = Path(tmp)
            data, scheme, model, reps, h, fp = fixture(td)
            initial_path = td / "initial.pt"
            initial = save_initial(initial_path, fp)
            settings = args_for(data, scheme, model, td / "actor.pt", init=str(initial_path))
            probe = torch.full((384, 13), .5)
            probe[:, 7] = torch.linspace(.28, .72, len(probe))
            history = torch.zeros(len(probe), 7)
            history[:, 0] = torch.tensor([-1., 0., 1.]).repeat(len(probe) // 3)
            before = deployed_error(initial, probe, history, reps, h)
            with contextlib.redirect_stdout(io.StringIO()):
                mbrl.train(settings)
            head, meta = mbrl.load_policy_head(td / "actor_final.pt")
            after = deployed_error(head, probe, history, reps, h)
            self.assertEqual(head.state_dim, 20)
            self.assertEqual(settings.hidden, 64)  # inherited, never silently reverted to CLI defaults
            self.assertEqual(meta["history_mode"], "prev_action")
            self.assertEqual(meta["goal_spec"], SPEC)
            self.assertEqual(meta["world_model_history_mode"], "prev_action")
            self.assertLess(after, .05, (before, after))
            self.assertLess(after, before * .55, (before, after))
            report = json.loads((td / "actor_report.json").read_text(encoding="utf-8"))
            self.assertTrue(report["policy_grad"]["nonzero"])
            self.assertGreater(report["dD_da"]["median"], .001)
            self.assertFalse(report["p1"]["pass"])
            print(f"  delayed true-dynamics greedy endpoint: {before:.4f} -> {after:.4f} m")

    def test_formal_history_mismatch_and_same_physical_case_split_are_rejected(self):
        with self.assertRaisesRegex(SystemExit, "history_mode"):
            mbrl.check_history_compatibility("prev_action", "none")
        with tempfile.TemporaryDirectory(prefix="jev_history_split_") as tmp:
            td = Path(tmp)
            data, _scheme, model, _reps, _h, _fp = fixture(td)
            contents = world.read_arrays(data)
            contents["case_uids"][24] = contents["case_uids"][0]
            np.savez_compressed(data, **contents)
            ck = torch.load(model, map_location="cpu", weights_only=True)
            ck["data_identity"] = world.data_fingerprint(data)
            ck["data_contract"] = world.load_data_contract(data)
            with self.assertRaisesRegex(SystemExit, "physical case"):
                mbrl.model_training_rows(ck, data, len(contents["states"]))

    def test_actual_train_rejects_old_wm_for_history_head_and_explicit_conflicts(self):
        with tempfile.TemporaryDirectory(prefix="jev_history_contract_") as tmp:
            td = Path(tmp)
            data, scheme, model, _reps, _h, fp = fixture(td)
            initial_path = td / "initial.pt"
            save_initial(initial_path, fp)
            settings = args_for(data, scheme, model, td / "out.pt", init=str(initial_path), steps=1)
            settings.hidden = 32
            with self.assertRaisesRegex(SystemExit, "hidden"):
                mbrl.train(settings)
            settings.hidden = None
            settings.history_mode = "none"
            with self.assertRaisesRegex(SystemExit, "history-mode"):
                mbrl.train(settings)
            settings.history_mode = None
            ck = torch.load(model, map_location="cpu", weights_only=True)
            old = world.ResidualEnsemble(hidden=4, layers=1, n_models=2)
            ck["state_dict"] = old.state_dict()
            ck["config"]["history_mode"] = "none"
            torch.save(ck, model)
            with self.assertRaisesRegex(SystemExit, "history_mode"):
                mbrl.train(settings)

    def test_real_bc_entrypoint_filters_forced_labels_but_keeps_their_context(self):
        with tempfile.TemporaryDirectory(prefix="jev_history_bc_") as tmp:
            td = Path(tmp)
            data, scheme, model, _reps, _h, _fp = fixture(td)
            contents = world.read_arrays(data)
            phase = np.zeros(len(contents["states"]), np.int64)
            phase[1::2] = 1
            contents["collection_phase"] = phase
            np.savez_compressed(data, **contents)
            ck = torch.load(model, map_location="cpu", weights_only=True)
            ck["data_identity"] = world.data_fingerprint(data)
            ck["data_contract"] = world.load_data_contract(data)
            torch.save(ck, model)
            settings = args_for(data, scheme, model, td / "bc.pt", hidden=16, layers=1,
                                history_mode="prev_action", epochs=1, sampling_mode="case")
            with contextlib.redirect_stdout(io.StringIO()):
                mbrl.bc_pretrain(settings)
            head, meta = mbrl.load_policy_head(td / "bc.pt")
            self.assertEqual(head.state_dim, 20)
            self.assertEqual(meta["history_mode"], "prev_action")
            report = json.loads((td / "bc.offline.json").read_text(encoding="utf-8"))
            self.assertEqual(report["forced_perturbation_labels_excluded"], 128)
            self.assertEqual(report["train"]["rows"], 96)
            self.assertEqual(report["val"]["rows"], 32)
            # Every row is now forced: neither pure BC nor an enabled BC regularizer may learn it.
            contents["collection_phase"][:] = 1
            np.savez_compressed(data, **contents)
            ck["data_identity"] = world.data_fingerprint(data)
            ck["data_contract"] = world.load_data_contract(data)
            torch.save(ck, model)
            with self.assertRaisesRegex(SystemExit, "BC.*监督"):
                mbrl.bc_pretrain(settings)
            settings.bc_coef = .1
            settings.init = str(td / "bc.pt")
            with self.assertRaisesRegex(SystemExit, "BC.*监督"):
                mbrl.train(settings)

    def test_forced_actions_are_context_but_not_teacher_targets(self):
        phase = np.array([0, 1, 2], np.int64)
        mask = mbrl.bc_supervision_mask({"collection_phase": phase}, 3)
        np.testing.assert_array_equal(mask, [True, False, True])
        actions = np.array([[1] * 6 + [2], [2] * 6 + [1], [1] * 6 + [2]])
        reps = np.tile(np.array([-2., 0., 2.]), (6, 1))
        previous = previous_action_features(actions, np.zeros(3, int), reps, 2)
        np.testing.assert_array_equal(previous[2], np.ones(7))
        with self.assertRaisesRegex(SystemExit, "collection_phase"):
            mbrl.bc_supervision_mask({"collection_phase": np.array([0, 4])}, 2)

    def test_actor_and_bc_sample_independent_case_balanced_pools(self):
        with tempfile.TemporaryDirectory(prefix="jev_history_sampling_") as tmp:
            td = Path(tmp)
            data, scheme, model, _reps, _h, fp = fixture(td)
            contents = world.read_arrays(data)
            phase = np.zeros(len(contents["states"]), np.int64)
            phase[1::2] = 1
            contents["collection_phase"] = phase
            np.savez_compressed(data, **contents)
            ck = torch.load(model, map_location="cpu", weights_only=True)
            ck["data_identity"] = world.data_fingerprint(data)
            ck["data_contract"] = world.load_data_contract(data)
            torch.save(ck, model)
            initial_path = td / "initial.pt"
            save_initial(initial_path, fp)
            settings = args_for(data, scheme, model, td / "actor.pt", init=str(initial_path),
                                sampling_mode="case", bc_coef=.1, steps=1)
            calls = []

            def tracked(pool, groups, *args, **kwargs):
                calls.append((np.asarray(pool).copy(), np.asarray(groups).copy(), kwargs.get("mode")))
                return world.sample_rows(pool, groups, *args, **kwargs)

            with patch.object(mbrl, "sample_rows", side_effect=tracked), contextlib.redirect_stdout(io.StringIO()):
                mbrl.train(settings)
            self.assertEqual(len(calls), 2)
            actor_pool, bc_pool = calls[0][0], calls[1][0]
            self.assertTrue((phase[actor_pool] == 1).any())
            self.assertTrue((phase[bc_pool] != 1).all())
            for _pool, groups, mode in calls:
                self.assertEqual(mode, "case")
                np.testing.assert_array_equal(groups, contents["case_uids"][contents["episode_ids"]])

    def test_eval_uses_executed_action_and_resets_history_each_episode(self):
        class ObservedHead(mbrl.PolicyHead):
            def __init__(self):
                super().__init__(n_bins=3, hidden=4, layers=1, state_dim=20)
                self.seen = []

            def forward(self, inputs):
                self.seen.append(inputs.detach().cpu().numpy().copy())
                axis, grip = torch.full((1, 6, 3), -20.), torch.full((1, 3), -20.)
                first = len(self.seen) % 2 == 1
                axis[:, :, 0 if first else 2] = 20.
                grip[:, 1 if first else 0] = 20.
                return axis, grip

        class FakeEnv:
            def __init__(self, **kwargs):
                self.init_dir = kwargs["init_dir"]
                self.bddl_files_dir = kwargs["bddl_files_dir"]

            def set_init_state(self, *_args, **_kwargs):
                pass

            def reset(self, *_args, **_kwargs):
                self.step_count = 0
                return {}

            def world_state_goal_spec(self):
                return SPEC.copy()

            def world_state(self):
                return np.full(13, .5), np.ones(13)

            def step(self, chosen):
                self.step_count += 1
                np.testing.assert_array_equal(chosen, [-1] * 6 + [1] if self.step_count == 1 else [1] * 6 + [0])
                return {}, 0., self.step_count == 2, {"success": self.step_count == 2, "truncated": False}

            def close(self):
                pass

        with tempfile.TemporaryDirectory(prefix="jev_history_eval_") as tmp:
            td = Path(tmp)
            reps = np.tile(np.array([-3., 0., 5.]), (6, 1))
            scheme = td / "scheme.json"
            scheme.write_text(json.dumps({"n_bins": 3, "horizon": 2, "reps": reps.tolist()}), encoding="utf-8")
            (td / (TASK + ".bddl")).write_text("toy case identity", encoding="utf-8")
            head = ObservedHead()
            meta = {"history_mode": "prev_action", "scheme_fp": world.scheme_fingerprint(reps, 2),
                    "task": TASK, "goal_spec": SPEC, "state_contract": mbrl.STATE_CONTRACT}
            settings = argparse.Namespace(head="read-only-head", scheme=str(scheme), device="cpu",
                                          bddl_dir=str(td), init_dir=str(td), max_steps=2,
                                          tasks=[TASK], episodes=2, episodes_per_task=None,
                                          seed=0, init_offset=0, out=None, allow_legacy_data=False)
            modules = {"env_libero": types.SimpleNamespace(LiberoRLEnv=FakeEnv),
                       "eval_vla": types.SimpleNamespace(resolve_task_inits=lambda *_: ("init", [np.array([0.]), np.array([1.])]))}
            with patch.dict(sys.modules, modules), patch.object(mbrl, "load_policy_head", return_value=(head, meta)), \
                    contextlib.redirect_stdout(io.StringIO()):
                mbrl.evaluate(settings)
            self.assertEqual(len(head.seen), 4)
            for first, second in ((0, 1), (2, 3)):
                np.testing.assert_array_equal(head.seen[first][0, 13:], np.zeros(7))
                np.testing.assert_array_equal(head.seen[second][0, 13:], [-1.5] * 6 + [1.])

    def test_legacy_13d_readonly_load_preserves_old_weights(self):
        with tempfile.TemporaryDirectory(prefix="jev_old_head_") as tmp:
            path = Path(tmp) / "head.pt"
            head = mbrl.PolicyHead(n_bins=3, hidden=16, layers=1)
            torch.save({"state_dict": head.state_dict(),
                        "config": {"n_bins": 3, "hidden": 16, "layers": 1}}, path)
            restored, meta = mbrl.load_policy_head(path)
            self.assertEqual(restored.state_dim, 13)
            self.assertEqual(meta["history_mode"], "none")
            state = torch.randn(5, 13)
            torch.testing.assert_close(head(state)[0], restored(state)[0])


if __name__ == "__main__":
    unittest.main(verbosity=2)
