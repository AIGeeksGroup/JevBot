#!/usr/bin/env python3
"""World-model data/holdout/open-loop regression tests. CPU only, no LIBERO.

    python rl/test_world_model_pipeline.py

Synthetic dynamics verify implementation, not real contact feasibility.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch

import merge_shards
import world_model as wm


class ExactDynamics(torch.nn.Module):
    def step(self, s, a, member=None, requires_grad=False):
        delta = torch.cat((a[:, :3] * .01, a[:, :3] * 0,
                           a[:, :1] * 0, a[:, :3] * .005,
                           a[:, :3] * 0), dim=1)
        return s + delta


def dataset(path, seed=0, episodes=8, steps=8):
    rng = np.random.default_rng(seed)
    states, next_states, actions = [], [], []
    for ep in range(episodes):
        state = rng.normal(0, .01, 13).astype(np.float32)
        state[10:13] = (1., .2, .8)
        for _ in range(steps):
            action = rng.integers(0, 3, 7)
            action[6] = 2
            continuous = np.r_[action[:6] - 1, 0].astype(np.float32)
            nxt = ExactDynamics().step(torch.from_numpy(state[None]),
                                        torch.from_numpy(continuous[None]))[0].numpy()
            states.append(state.copy()); next_states.append(nxt.copy()); actions.append(action)
            state = nxt
    count = episodes * steps
    eid = np.repeat(np.arange(episodes), steps)
    done = np.zeros(count, bool); done[steps - 1::steps] = True
    spec = {"move": {"predicate": "On", "object": "bowl", "target": "plate",
                     "target_kind": "object", "goal_offset": [0, 0, 0]}}
    data = dict(states=np.asarray(states), next_states=np.asarray(next_states),
                actions=np.asarray(actions, np.int64), rewards=np.zeros(count, np.float32),
                dones=done, successes=np.zeros(count, bool),
                state_masks=np.ones((count, 13), np.float32), next_state_masks=np.ones((count, 13), np.float32),
                task_ids=np.zeros(count, np.int64), episode_ids=eid,
                episode_success=np.zeros(episodes, bool), episode_truncated=np.ones(episodes, bool),
                episode_steps=np.full(episodes, steps, np.int64), episode_task=np.zeros(episodes, np.int64),
                episode_success_of_transition=np.zeros(count, bool),
                episode_uids=np.asarray([f"synthetic-{seed}-{ep}" for ep in range(episodes)]),
                contact_flags=np.ones(count, bool), next_contact_flags=np.ones(count, bool),
                contact_valid=np.ones(count, bool), next_contact_valid=np.ones(count, bool),
                tasks=np.asarray(["move"]), schema_version=np.int64(3),
                state_contract=np.str_(wm.STATE_CONTRACT), data_source=np.str_("synthetic"),
                goal_specs_json=np.str_(json.dumps(spec)), scheme_fp=np.str_(wm.scheme_fingerprint(reps(), 1)))
    np.savez_compressed(path, **data)
    return data


def reps():
    return np.tile(np.arange(3, dtype=float) - 1, (6, 1))


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="jevbot_wm_")
        self.root = Path(self.tmp.name)
        self.path = self.root / "data.npz"
        self.data = dataset(self.path)
        self.scheme = self.root / "scheme.json"
        self.scheme.write_text(json.dumps({"reps": reps().tolist(), "n_bins": 3, "horizon": 1}))

    def tearDown(self):
        self.tmp.cleanup()

    def test_episode_holdout_never_falls_back(self):
        eid = self.data["episode_ids"]
        tr, val, desc = wm.make_split(len(eid), eid, None, .25, 3)
        self.assertEqual(desc["by"], "episode")
        self.assertFalse(set(eid[tr]) & set(eid[val]))
        with self.assertRaises(SystemExit):
            wm.make_split(len(eid), None, None, .25, 3)
        with self.assertRaises(SystemExit):
            wm.make_split(len(eid), eid, None, .25, 3, holdout_tasks=1)

    def test_episode_balanced_sampling_does_not_let_long_episode_dominate(self):
        eids = np.r_[np.zeros(100, np.int64), np.ones(10, np.int64)]
        pool = np.arange(len(eids))
        balanced = wm.sample_rows(pool, eids, 20000, np.random.default_rng(4), mode="episode")
        transition = wm.sample_rows(pool, eids, 20000, np.random.default_rng(4),
                                    mode="transition", replace=True)
        self.assertAlmostEqual(float((eids[balanced] == 0).mean()), .5, delta=.02)
        self.assertAlmostEqual(float((eids[transition] == 0).mean()), 100 / 110, delta=.02)

    def test_endpoint_report_keeps_window_and_episode_weighting_separate(self):
        # Episode 0 contributes 100 poor windows; episode 1 one good window.
        eids = np.r_[np.zeros(100, np.int64), np.ones(1, np.int64)]
        errors = np.zeros((101, 13), np.float32)
        errors[:100, 0] = .100
        errors[100, 0] = .001
        masks = np.ones_like(errors)
        report = wm.endpoint_diagnostics(errors, masks, np.arange(101), eids,
                                         np.zeros(101, bool), np.zeros(101, bool),
                                         eids == 1)
        self.assertGreater(report["all"]["window_weighted"]["eef_mm"], 99)
        self.assertAlmostEqual(report["all"]["episode_equal"]["eef_mm"],
                               float(np.sqrt((100 ** 2 + 1 ** 2) / 2)), places=4)
        self.assertEqual(report["success"]["windows"], 1)
        self.assertEqual(report["failure"]["windows"], 100)

    def test_last_terminal_transition_and_exact_h_endpoint(self):
        s, ai, s2, _, done, _ = wm.load_npz(self.path)
        a = wm.normalize_action(ai, reps(), 1)
        result = wm.rollout_error(ExactDynamics(), s, a, s2, [56], 8, "cpu",
                                  episode_ids=self.data["episode_ids"], dones=done,
                                  masks=self.data["state_masks"])
        self.assertEqual(result["n_full"], 1)  # reaches the final row in the whole file
        self.assertTrue(result["open_loop_final_is_horizon"])
        self.assertLess(result["open_loop_final"]["obj_mm"], .001)
        short = wm.rollout_error(ExactDynamics(), s, a, s2, [63], 2, "cpu",
                                 episode_ids=self.data["episode_ids"], dones=done)
        self.assertFalse(short["open_loop_final_is_horizon"])
        self.assertIsNone(short["open_loop_final"]["obj_mm"])
        self.assertEqual(short["open_loop_curve"][-1]["k"], 1)

    def test_rollouts_stop_at_done_pool_and_state_discontinuity(self):
        s, _, s2, _, done, _ = wm.load_npz(self.path)
        eid = self.data["episode_ids"]
        self.assertEqual(wm.trajectory_lengths(s, s2, eid, done)[7], 1)
        self.assertEqual(wm.trajectory_lengths(s, s2, eid, done, pool=[0, 1, 3])[0], 2)
        broken = s.copy(); broken[1, 0] += 1
        self.assertEqual(wm.trajectory_lengths(broken, s2, eid, done)[0], 1)
        with self.assertRaises(SystemExit):
            wm.trajectory_lengths(s, s2, None, done)

    def test_masks_clean_hidden_nan_and_cannot_turn_missing_object_into_zero_error(self):
        s, _, s2, *_ = wm.load_npz(self.path)
        self.data["state_masks"][:, 7:10] = 0
        self.data["next_state_masks"][:, 7:10] = 0
        self.data["states"][:, 7:10] = np.nan
        self.data["next_states"][:, 7:10] = np.nan
        np.savez_compressed(self.path, **self.data)
        s, s2, masks = wm.clean_states(self.path, self.data["states"], self.data["next_states"])
        self.assertTrue(np.isfinite(s).all())
        self.assertIsNone(wm._pose_err(s - s2, masks)["obj_mm"])
        self.data["states"][0, 0] = np.nan
        np.savez_compressed(self.path, **self.data)
        with self.assertRaises(SystemExit):
            wm.clean_states(self.path, self.data["states"], self.data["next_states"])

    def test_action_diagnostics_distinguish_correct_from_action_independent(self):
        s, ai, s2, *_ = wm.load_npz(self.path)
        a = wm.normalize_action(ai, reps(), 1)
        report = wm.action_diagnostics(ExactDynamics(), s, a, s2, np.arange(len(s)),
                                       self.data["state_masks"], "cpu", 0,
                                       self.data["contact_flags"], self.data["contact_valid"])
        self.assertLess(report["recorded_obj_mm"], report["shuffled_obj_mm"])
        self.assertLess(report["recorded_obj_mm"], report["persistence_obj_mm"])
        self.assertGreater(report["dD_da"], 0)

    def test_perfect_synthetic_rollout_is_not_real_contact_evidence(self):
        d = dataset(self.path, episodes=4, steps=40)
        s, ai, s2, _, done, _ = wm.load_npz(self.path)
        a = wm.normalize_action(ai, reps(), 1)
        starts = np.r_[np.arange(8), np.arange(40, 48)]
        result = wm.rollout_error(ExactDynamics(), s, a, s2, starts, 32, "cpu",
                                  episode_ids=d["episode_ids"], dones=done, masks=d["state_masks"],
                                  contact_flags=d["contact_flags"], contact_valid=d["contact_valid"])
        self.assertLess(result["open_loop_final"]["obj_mm"], .001)
        diag = wm.action_diagnostics(ExactDynamics(), s, a, s2, np.arange(len(s)), d["state_masks"],
                                     "cpu", 0, d["contact_flags"], d["contact_valid"])
        args = argparse.Namespace(all_transitions=False)
        assessment = wm.p1_assessment([result], diag, wm.load_data_contract(self.path),
                                      {"split": {"by": "episode"}}, args)
        self.assertEqual(assessment["status"], "not_ready")
        self.assertTrue(any("LIBERO" in reason for reason in assessment["missing_evidence"]))

    def test_semantic_goal_and_reused_case_are_rejected(self):
        self.data["next_states"][0, 10] += .1
        np.savez_compressed(self.path, **self.data)
        with self.assertRaises(SystemExit):
            wm.validate_data_contract(self.path)
        self.data = dataset(self.path)
        self.data["episode_uids"][1] = self.data["episode_uids"][0]
        np.savez_compressed(self.path, **self.data)
        with self.assertRaises(SystemExit):
            wm.validate_data_contract(self.path)

    def test_merge_preserves_contacts_masks_semantics_and_unique_ids(self):
        second = self.root / "second.npz"; recovery = dataset(second, seed=1)
        recovery["collection_phase"] = np.zeros(len(recovery["states"]), np.int64)
        np.savez_compressed(second, **recovery)
        merged = merge_shards.merge([self.path, second], self.root / "merged.npz")
        self.assertEqual(len(np.unique(merged["episode_ids"])), 16)
        self.assertEqual(len(set(merged["episode_uids"])), 16)
        self.assertEqual(merged["collection_phase"].dtype, np.int64)
        for key in ("state_masks", "next_state_masks", "contact_flags", "next_contact_flags", "contact_valid", "next_contact_valid"):
            self.assertTrue(np.array_equal(merged[key][:64], self.data[key]))
        wm.validate_data_contract(self.root / "merged.npz")
        self.assertEqual(wm.load_data_contract(self.root / "merged.npz"), wm.load_data_contract(self.path))

    def test_merge_rejects_duplicate_content_case_semantics_and_missing_fields(self):
        duplicate = self.root / "copy.npz"; duplicate.write_bytes(self.path.read_bytes())
        with self.assertRaises(SystemExit):
            merge_shards.merge([self.path, duplicate], self.root / "out.npz")
        second = self.root / "second.npz"; other = dataset(second, seed=1)
        other["episode_uids"][0] = self.data["episode_uids"][0]
        np.savez_compressed(second, **other)
        with self.assertRaises(SystemExit):
            merge_shards.merge([self.path, second], self.root / "out.npz")
        other = dataset(second, seed=1)
        spec = json.loads(str(other["goal_specs_json"])); spec["move"]["predicate"] = "In"
        other["goal_specs_json"] = np.str_(json.dumps(spec)); np.savez_compressed(second, **other)
        with self.assertRaises(SystemExit):
            merge_shards.merge([self.path, second], self.root / "out.npz")
        other = dataset(second, seed=1); del other["contact_valid"]
        np.savez_compressed(second, **other)
        with self.assertRaises(SystemExit):
            merge_shards.merge([self.path, second], self.root / "out.npz")

    def test_checkpoint_indices_bound_to_data_and_train_only_dimension_statistics(self):
        tr, val, _ = wm.make_split(len(self.data["states"]), self.data["episode_ids"],
                                  self.data["task_ids"], .25, 0)
        self.data["state_masks"][tr, 6] = self.data["next_state_masks"][tr, 6] = 0
        np.savez_compressed(self.path, **self.data)
        ckpt = self.root / "wm.pt"
        args = argparse.Namespace(data=str(self.path), scheme=str(self.scheme), out=str(ckpt),
                                  epochs=2, batch_size=16, lr=.001, hidden=16, layers=1,
                                  n_models=2, val_frac=.25, split_by="episode", holdout_tasks=0,
                                  seed=0, device="cpu", allow_legacy_data=False,
                                  rollout_horizon=4, rollout_coef=.5, position_weight=3.0,
                                  sampling_mode="episode")
        with contextlib.redirect_stdout(io.StringIO()):
            wm.train(args)
        ck = torch.load(ckpt, map_location="cpu")
        self.assertEqual(ck["config"]["dim_mask"][6], 0)  # val availability cannot enable a dimension
        self.assertEqual(ck["config"]["rollout_horizon"], 4)
        self.assertEqual(ck["config"]["rollout_coef"], .5)
        self.assertEqual(ck["config"]["position_weight"], 3.0)
        self.assertEqual(ck["config"]["sampling_mode"], "episode")
        self.assertTrue(np.isfinite(ck["best_open_loop_val"]))
        self.assertEqual(ck["data_identity"], wm.data_fingerprint(self.path))
        self.assertTrue(np.array_equal(ck["val_idx"], val))
        report = self.root / "eval.json"
        ev = argparse.Namespace(data=str(self.path), scheme=str(self.scheme), ckpt=str(ckpt),
                                horizons=[1, 8, 32], n_rollouts=8, all_transitions=False,
                                report=str(report), seed=0, device="cpu", allow_legacy_data=False)
        with contextlib.redirect_stdout(io.StringIO()):
            wm.evaluate(ev)
        result = json.loads(report.read_text())
        self.assertNotEqual(result["p1"]["status"], "pass")
        self.assertEqual(result["results"][1]["n_full"], 2)
        self.assertIsNone(result["results"][2]["open_loop_final"]["obj_mm"])
        self.data["actions"][0, 0] = (self.data["actions"][0, 0] + 1) % 3
        np.savez_compressed(self.path, **self.data)
        with self.assertRaisesRegex(SystemExit, "data_identity"):
            wm.evaluate(ev)
        # Fresh external episodes may be evaluated, while training-init reuse cannot.
        external = self.root / "external.npz"
        outside = dataset(external, seed=12)
        ev.data = str(external); ev.external_holdout = True
        with contextlib.redirect_stdout(io.StringIO()):
            wm.evaluate(ev)
        outside["episode_uids"][0] = ck["train_episode_uids"][0]
        np.savez_compressed(external, **outside)
        with self.assertRaisesRegex(SystemExit, "episode_uids"):
            wm.evaluate(ev)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
