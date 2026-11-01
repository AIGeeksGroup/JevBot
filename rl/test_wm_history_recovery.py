"""CPU regression for causal action context, physical-case holdout and RMS gates.

These analytic/synthetic checks establish implementation behavior, not real P1.
Run: python rl/test_wm_history_recovery.py
"""
import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch

from action_context import action_features, previous_action_features
import merge_shards
import world_model as wm
from case_identity import row_case_uids


class HistoryDynamics(torch.nn.Module):
    history_mode = "prev_action"

    def step(self, state, action, member=None, requires_grad=False, *, previous_action=None):
        if previous_action is None:
            raise ValueError("previous_action required")
        delta = torch.zeros_like(state)
        delta[:, 0:3] = .01 * (action[:, :3] + 2 * previous_action[:, :3])
        delta[:, 7:10] = .005 * (action[:, :3] + 2 * previous_action[:, :3])
        return state + delta


def write_data(path, cases=("a", "a", "b", "b", "c", "c", "d", "d"), seed=0, length=12):
    rng = np.random.default_rng(seed)
    states, nxt, actions = [], [], []
    reps = np.tile(np.arange(3, dtype=float) - 1, (6, 1))
    for case in cases:
        state = np.zeros(13, np.float32)
        state[:3] = (.4, .2, .8); state[7:10] = (.3, .2, .8); state[10:13] = (1., .2, .8)
        previous = np.zeros(7, np.float32)
        for _ in range(length):
            a = rng.integers(0, 3, 7, dtype=np.int64)
            physical = action_features(a, reps, 1)
            ns = HistoryDynamics().step(torch.from_numpy(state[None]), torch.from_numpy(physical[None]),
                                        previous_action=torch.from_numpy(previous[None]))[0].numpy()
            states.append(state.copy()); nxt.append(ns.copy()); actions.append(a)
            previous, state = physical, ns
    ne, n = len(cases), len(states)
    done = np.zeros(n, bool); done[length - 1::length] = True
    phase = np.tile(np.r_[np.zeros(2, np.uint8), np.ones(1, np.uint8), np.full(length - 3, 2, np.uint8)], ne)
    d = dict(states=np.asarray(states), next_states=np.asarray(nxt), actions=np.asarray(actions),
             rewards=np.zeros(n, np.float32), dones=done, successes=np.zeros(n, bool),
             state_masks=np.ones((n, 13), np.float32), next_state_masks=np.ones((n, 13), np.float32),
             task_ids=np.zeros(n, np.int64), episode_ids=np.repeat(np.arange(ne), length),
             episode_success=np.zeros(ne, bool), episode_truncated=np.ones(ne, bool),
             episode_steps=np.full(ne, length, np.int64), episode_task=np.zeros(ne, np.int64),
             episode_success_of_transition=np.zeros(n, bool),
             episode_uids=np.asarray([f"rollout-{seed}-{i}" for i in range(ne)]), case_uids=np.asarray(cases),
             tasks=np.asarray(["move"]), schema_version=np.int64(3),
             state_contract=np.str_(wm.STATE_CONTRACT), scheme_fp=np.str_(wm.scheme_fingerprint(reps, 1)),
             data_source=np.str_("synthetic"),
             goal_specs_json=np.str_(json.dumps({"move": {"predicate": "on", "object": "bowl", "target": "plate",
                                                          "target_kind": "object", "goal_offset": [0, 0, 0]}})),
             collection_phase=phase, recovery_spec_json=np.str_(json.dumps({"mode": "kick", "seed": seed})),
             collection_run_id=np.str_(f"run-{seed}"), policy_source_fp=np.str_("frozen-policy"),
             contact_flags=np.ones(n, bool), next_contact_flags=np.ones(n, bool),
             contact_valid=np.ones(n, bool), next_contact_valid=np.ones(n, bool))
    np.savez_compressed(path, **d)
    return d, reps


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="wm_history_")
        self.root = Path(self.tmp.name)
        self.path = self.root / "data.npz"
        self.data, self.reps = write_data(self.path)

    def tearDown(self):
        self.tmp.cleanup()

    def test_model_context_shape_gradient_and_legacy_checkpoint(self):
        model = wm.ResidualEnsemble(hidden=8, layers=1, n_models=2, history_mode="prev_action")
        s = torch.zeros(2, 13)
        a = torch.zeros(2, 7, requires_grad=True)
        prev = torch.ones(2, 7, requires_grad=True)
        with self.assertRaises(ValueError):
            model(s, a)
        self.assertEqual(model(s, a, previous_action=prev).shape, (2, 2, 13))
        next_state = model.step(s, a, requires_grad=True, previous_action=prev)
        ga, gp = torch.autograd.grad(next_state.sum(), (a, prev))
        self.assertGreater(float(ga.abs().sum()), 0)
        self.assertGreater(float(gp.abs().sum()), 0)
        old = wm.ResidualEnsemble(hidden=8, layers=1, n_models=2)
        ck = self.root / "old.pt"
        torch.save({"config": {"hidden": 8, "layers": 1, "n_models": 2}, "state_dict": old.state_dict()}, ck)
        self.assertEqual(wm.load_model(ck, "cpu").history_mode, "none")

    def test_open_loop_uses_starting_history_then_its_own_applied_action(self):
        d = self.data
        a = wm.normalize_action(d["actions"], self.reps, 1)
        previous = previous_action_features(d["actions"], d["episode_ids"], self.reps, 1)
        self.assertTrue(np.array_equal(previous[::12], np.zeros((8, 7))))
        # Poison future recorded contexts: one-step diagnostics see them, while
        # a causal open loop must use only the initial context and applied actions.
        previous[2:5] = 99
        result = wm.rollout_error(HistoryDynamics(), d["states"], a, d["next_states"], [1], 4, "cpu",
                                  episode_ids=d["episode_ids"], dones=d["dones"],
                                  masks=d["state_masks"], previous_actions=previous,
                                  case_ids=row_case_uids(d), collection_phase=d["collection_phase"])
        self.assertLess(result["open_loop_final"]["obj_mm"], .001)
        self.assertGreater(result["step"]["obj_mm"], 1)
        self.assertEqual(result["endpoint_diagnostics"]["recovery"]["windows"], 1)

    def test_case_holdout_exposure_and_case_balanced_sampling(self):
        cases = row_case_uids(self.data)
        tr, val, split = wm.make_split(len(cases), self.data["episode_ids"], self.data["task_ids"],
                                       .5, 0, case_ids=cases)
        self.assertEqual(split["by"], "case")
        self.assertFalse(set(cases[tr]) & set(cases[val]))
        self.assertEqual(wm.episode_uids_for_rows(self.path, val), sorted(set(map(str, cases[val]))))
        # Duplicate rollouts do not change physical-case sampling probabilities.
        biased = np.asarray(["many"] * 99 + ["one"])
        rows = wm.sample_rows(np.arange(100), biased, 5000, np.random.default_rng(4), mode="case")
        self.assertAlmostEqual(float((biased[rows] == "one").mean()), .5, delta=.04)
        with self.assertRaises(SystemExit):
            wm.make_split(len(cases), self.data["episode_ids"], self.data["task_ids"], .5, 0,
                          split_by="transition", case_ids=cases)

    def frozen_plan(self):
        contract = wm.load_data_contract(self.path)
        plan = {"schema": "jevbot-recovery-case-plan-v1", "task": "move",
                "state_contract": contract["state_contract"], "scheme_fp": contract["scheme_fp"],
                "goal_spec": contract["goal_specs"]["move"], "source_data_identity": "original-source",
                "sealed_init_start": 40,
                "train": [{"case_uid": c, "init_idx": i + 10, "seed": i} for i, c in enumerate(("a", "b"))],
                "validation": [{"case_uid": c, "init_idx": i + 12, "seed": i} for i, c in enumerate(("c", "d"))]}
        path = self.root / "case_plan.json"
        path.write_text(json.dumps(plan))
        return path, plan

    def test_frozen_case_plan_keeps_repeated_rollouts_and_rejects_unknown_or_changed_semantics(self):
        path, plan = self.frozen_plan()
        cases = row_case_uids(self.data)
        contract = wm.load_data_contract(self.path)
        tr, val, desc = wm.split_from_case_plan(path, cases, contract)
        self.assertEqual(set(cases[tr]), {"a", "b"})
        self.assertEqual(set(cases[val]), {"c", "d"})
        self.assertEqual(desc["case_plan_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        unknown = cases.copy(); unknown[0] = "z"
        with self.assertRaises(SystemExit):
            wm.split_from_case_plan(path, unknown, contract)
        plan["task"] = "another_task"; path.write_text(json.dumps(plan))
        with self.assertRaises(SystemExit):
            wm.split_from_case_plan(path, cases, contract)

    def test_case_equal_rms_is_not_mean_of_rms_or_rollout_weighted(self):
        errors = np.zeros((11, 13)); errors[:10, 0] = .003; errors[10, 0] = .004
        cases = np.asarray(["repeated"] * 10 + ["single"])
        diagnostics = wm.endpoint_diagnostics(errors, np.ones_like(errors), np.arange(11),
                                               np.arange(11), np.ones(11, bool), np.ones(11, bool),
                                               case_ids=cases)
        expected = np.sqrt((3 ** 2 + 4 ** 2) / 2)
        ce = diagnostics["all"]["case_equal"]
        self.assertEqual(ce["cases"], 2)
        self.assertAlmostEqual(ce["eef_mm"], expected)
        self.assertNotAlmostEqual(ce["eef_mm"], 3.5)
        self.assertNotAlmostEqual(ce["eef_mm"], diagnostics["all"]["episode_equal"]["eef_mm"])

    def test_gate_uses_h8_case_rms_and_does_not_count_repeated_cases(self):
        errors = np.zeros((16, 13)); errors[8:, 0] = .05
        cases = np.asarray(["a"] * 8 + ["b"] * 8)
        def row(cids, err):
            diag = wm.endpoint_diagnostics(err, np.ones_like(err), np.arange(16), np.arange(16),
                                           np.ones(16, bool), np.ones(16, bool), case_ids=cids)
            return {"horizon": 8, "n_full": 16, "n_cases": len(set(cids)), "finite": True,
                    "endpoint_diagnostics": diag}
        sensitivity = {"contact_subset": True, "n": 16, "n_cases": 2,
                       "case_equal": {"recorded_obj_mm": 1, "shuffled_obj_mm": 2,
                                      "persistence_obj_mm": 3, "action_effect_obj_mm": 1}}
        contract = {"schema_version": 3, "data_source": "libero"}
        args = argparse.Namespace(all_transitions=False, gate_horizon=8)
        result = wm.p1_assessment([row(cases, errors)], sensitivity, contract, {"split": {"by": "case"}}, args)
        self.assertEqual(result["status"], "fail")  # mean(RMS)=25 would falsely pass EEF<30
        one_case = np.asarray(["same"] * 16)
        result = wm.p1_assessment([row(one_case, np.zeros_like(errors))], sensitivity,
                                  contract, {"split": {"by": "case"}}, args)
        self.assertEqual(result["status"], "not_ready")
        h8 = row(cases, np.zeros_like(errors))
        h32 = {**h8, "horizon": 32, "finite": False}
        result = wm.p1_assessment([h8, h32], sensitivity, contract, {"split": {"by": "case"}}, args)
        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["h32_role"], "diagnostic")

    def test_merge_allows_repeated_case_not_duplicate_rollout_and_preserves_phases(self):
        other = self.root / "second.npz"
        d2, _ = write_data(other, cases=("a", "e"), seed=10)
        merged_path = self.root / "merged.npz"
        merged = merge_shards.merge([self.path, other], merged_path)
        self.assertEqual(len(set(merged["case_uids"])), 5)
        self.assertEqual(len(set(merged["episode_uids"])), 10)
        self.assertTrue(np.array_equal(merged["collection_phase"][-24:], d2["collection_phase"]))
        specs = json.loads(str(merged["recovery_spec_json"]))["shards"]
        self.assertEqual([s["seed"] for s in specs], [0, 10])
        wm.validate_data_contract(merged_path)
        d2["episode_uids"][0] = self.data["episode_uids"][0]
        np.savez_compressed(other, **d2)
        with self.assertRaises(SystemExit):
            merge_shards.merge([self.path, other], self.root / "bad.npz")

    def test_missing_phase_legacy_bc_is_allowed_but_known_random_or_epsilon_is_rejected(self):
        legacy = dict(self.data)
        del legacy["collection_phase"]
        del legacy["recovery_spec_json"]
        np.savez_compressed(self.path, **legacy)
        sidecar = self.path.with_suffix(".meta.json")
        sidecar.write_text(json.dumps({"epsilon": 0, "policy": {"loader": "native_teacher"}}))
        result = merge_shards.merge([self.path], self.root / "legacy_merged.npz")
        self.assertTrue(np.all(result["collection_phase"] == 0))
        provenance = json.loads(str(result["shard_provenance_json"]))
        self.assertEqual(provenance[0]["phase_source"], "legacy_assumed_policy")
        for meta in ({"epsilon": .1}, {"epsilon": 0, "policy": {"loader": "uniform_random"}}):
            sidecar.write_text(json.dumps(meta))
            with self.assertRaisesRegex(SystemExit, "random/epsilon"):
                merge_shards.merge([self.path], self.root / "bad_legacy.npz")

    def test_train_multi_step_history_checkpoint_and_evaluation(self):
        scheme = self.root / "scheme.json"
        scheme.write_text(json.dumps({"n_bins": 3, "horizon": 1, "reps": self.reps.tolist()}))
        ckpt = self.root / "wm.pt"
        args = argparse.Namespace(data=str(self.path), scheme=str(scheme), out=str(ckpt), epochs=2,
                                  batch_size=16, lr=.001, hidden=16, layers=1, n_models=2,
                                  val_frac=.5, split_by="episode", holdout_tasks=0, seed=0,
                                  device="cpu", history_mode="prev_action", sampling_mode="case",
                                  rollout_horizon=3, rollout_coef=1., position_weight=1.)
        args.case_plan = str(self.frozen_plan()[0])
        with contextlib.redirect_stdout(io.StringIO()):
            wm.train(args)
        ck = torch.load(ckpt, map_location="cpu", weights_only=True)
        self.assertEqual(ck["config"]["history_mode"], "prev_action")
        self.assertEqual(ck["split"]["by"], "case")
        self.assertEqual(set(ck["val_case_uids"]), {"c", "d"})
        self.assertEqual(ck["case_plan_sha256"], hashlib.sha256(Path(args.case_plan).read_bytes()).hexdigest())
        self.assertFalse(set(ck["train_case_uids"]) & set(ck["val_case_uids"]))
        eval_args = argparse.Namespace(data=str(self.path), scheme=str(scheme), ckpt=str(ckpt),
                                       horizons=[1, 3, 8, 32], n_rollouts=128, all_windows=True,
                                       all_transitions=False, report=str(self.root / "eval.json"),
                                       seed=0, device="cpu", gate_horizon=8)
        with contextlib.redirect_stdout(io.StringIO()):
            wm.evaluate(eval_args)
        report = json.loads((self.root / "eval.json").read_text())
        self.assertEqual(report["results"][2]["n_cases"], 2)
        self.assertNotEqual(report["p1"]["status"], "pass")  # synthetic cannot establish real feasibility
        self.assertGreater(report["results"][2]["endpoint_diagnostics"]["recovery"]["windows"], 0)

    def test_evaluation_loads_checkpoint_weights_only(self):
        scheme = self.root / "scheme.json"
        scheme.write_text(json.dumps({"n_bins": 3, "horizon": 1, "reps": self.reps.tolist()}))
        ckpt = self.root / "wm.pt"
        args = argparse.Namespace(data=str(self.path), scheme=str(scheme), out=str(ckpt), epochs=1,
                                  batch_size=16, lr=.001, hidden=8, layers=1, n_models=2,
                                  val_frac=.5, split_by="episode", holdout_tasks=0, seed=0,
                                  device="cpu", history_mode="none", sampling_mode="episode",
                                  rollout_horizon=1, rollout_coef=0., position_weight=1.)
        with contextlib.redirect_stdout(io.StringIO()):
            wm.train(args)
        original_load = torch.load
        calls = []

        def checked_load(*load_args, **load_kwargs):
            calls.append(load_kwargs.get("weights_only"))
            if load_kwargs.get("weights_only") is not True:
                raise AssertionError("checkpoint load must use weights_only=True")
            return original_load(*load_args, **load_kwargs)

        eval_args = argparse.Namespace(data=str(self.path), scheme=str(scheme), ckpt=str(ckpt),
                                       horizons=[1], n_rollouts=8, all_windows=True,
                                       all_transitions=False, report=str(self.root / "eval.json"),
                                       seed=0, device="cpu", gate_horizon=1)
        with mock.patch.object(wm.torch, "load", side_effect=checked_load), \
                contextlib.redirect_stdout(io.StringIO()):
            wm.evaluate(eval_args)
        self.assertEqual(calls, [True, True])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
