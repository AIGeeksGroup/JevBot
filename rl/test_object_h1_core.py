"""CPU behavior checks for paired, shared-case Object-H1 diagnostics.

No optimizer, simulator, credentials or network are used here.
"""
from copy import deepcopy
import json
import unittest

import numpy as np
import torch

from constrained_fit_core import FitData
from wm_objective_isolation import make_inner_folds
import object_h1_core as core


def fixture_data(length=6):
    # Two adjacent rollouts of case00 verify reset and physical-case grouping.
    case_numbers = [0, 0] + list(range(1, 20))
    states, following, actions = [], [], []
    rng = np.random.default_rng(42)
    for case in case_numbers:
        state = np.zeros(13, np.float32)
        state[:3] = (.3 + case * .01, .2, .8)
        state[6] = .02
        state[7:10] = (.2 + case * .01, .3, .8)
        state[10:13] = (.6, .3, .8)
        for step in range(length):
            action = rng.uniform(-.1, .1, 7).astype(np.float32)
            nxt = state.copy()
            nxt[0] += .01
            nxt[6] += .001
            if step < 2:
                nxt[7] += .002
            states.append(state.copy()); following.append(nxt.copy()); actions.append(action)
            state = nxt
    n = len(states)
    ids = np.repeat(np.arange(len(case_numbers)), length)
    case_ids = np.asarray([f"case{case:02d}" for case in case_numbers])
    done = np.zeros(n, bool); done[length - 1::length] = True
    original_train = np.flatnonzero(ids < 17)
    outer_val = np.flatnonzero(ids >= 17)
    return FitData(S=np.asarray(states), S2=np.asarray(following), A=np.asarray(actions),
        M=np.ones((n, 13), np.float32), state_masks=np.ones((n, 13), np.float32),
        next_masks=np.ones((n, 13), np.float32), D=done, eids=ids,
        row_cases=case_ids[ids], episode_uids=np.asarray([f"rollout-{i}" for i in range(len(case_numbers))]),
        episode_success=np.zeros(len(case_numbers), bool), phase=np.zeros(n, np.int64),
        train_rows=original_train, val_rows=outer_val, identity="synthetic-object-h1-data",
        contract={}, scheme_fp="synthetic-scheme", case_plan_sha256="frozen-source-plan",
        source_hashes={"data_sha256": "synthetic-data-sha", "reference_checkpoint_sha256": "synthetic-reference"})


class ConstantDelta(torch.nn.Module):
    def forward(self, features):
        result = features.new_zeros((len(features), 3))
        result[:, 0] = .006  # metres, not a standardized target
        return result


class ObjectH1CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.data = fixture_data()

    def test_folds_reproduce_frozen_original_train_partition_and_keep_same_case_together(self):
        plan = core.fold_plan(self.data)
        groups, folds = make_inner_folds(self.data)
        self.assertEqual(plan["groups"], groups)
        self.assertEqual(plan["folds"], folds)
        self.assertTrue(plan["diagnostic_only"])
        self.assertEqual(plan["gate_status"], "not_evaluated")
        self.assertFalse(plan["bptt_started"])
        train0, dev0 = core.fold_rows(self.data, plan, "fold0")
        train1, dev1 = core.fold_rows(self.data, plan, "fold1")
        self.assertEqual(len(set(self.data.row_cases[train0])), 8)
        self.assertEqual(len(set(self.data.row_cases[dev0])), 8)
        self.assertFalse(set(self.data.row_cases[train0]) & set(self.data.row_cases[dev0]))
        self.assertFalse(set(train0) & set(self.data.val_rows))
        self.assertFalse(set(dev0) & set(self.data.val_rows))
        self.assertEqual(set(train0) | set(dev0), set(self.data.train_rows))
        np.testing.assert_array_equal(train0, dev1)
        np.testing.assert_array_equal(dev0, train1)
        case0_rows = set(np.flatnonzero(self.data.row_cases == "case00"))
        self.assertTrue(case0_rows.issubset(set(train0)) or case0_rows.issubset(set(dev0)))

    def test_fold_plan_rejects_tampering_stale_sources_and_outer_validation(self):
        original = core.fold_plan(self.data)
        for key in ("data_identity", "case_plan_sha256", "feature_contract"):
            changed = deepcopy(original); changed[key] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                core.validate_fold_plan(self.data, changed)
        changed = deepcopy(original)
        changed["folds"]["fold0"]["train_cases"][0] = "case19"
        with self.assertRaises(ValueError):
            core.validate_fold_plan(self.data, changed)
        self.data.source_hashes["data_sha256"] = "new-bytes"
        with self.assertRaises(ValueError):
            core.validate_fold_plan(self.data, original)
        with self.assertRaises(ValueError):
            core.fit_normalizer(self.data, self.data.val_rows)
        with self.assertRaises(ValueError):
            core.evaluate_h1(core.ObjectH1(hidden=4, layers=1), self.data, self.data.val_rows,
                             "zero_history", core.fit_normalizer(self.data, self.data.train_rows))

    def test_causal_delta_uses_past_state_and_resets_even_for_repeated_physical_case(self):
        context, valid = core.causal_delta(self.data)
        np.testing.assert_allclose(context[1], (self.data.S[1] - self.data.S[0])[core.DELTA_INDICES])
        self.assertTrue(valid[1].all())
        for row in (0, 6, 12):
            np.testing.assert_array_equal(context[row], 0)
            self.assertFalse(valid[row].any())
        # Current target and future observations must not influence current inputs.
        self.data.S2[2] += 1000
        self.data.S[4:] += 999
        altered, altered_valid = core.causal_delta(self.data)
        np.testing.assert_array_equal(altered[:3], context[:3])
        np.testing.assert_array_equal(altered_valid[:3], valid[:3])

    def test_history_masks_done_and_broken_chain_never_fabricate_valid_delta(self):
        self.data.state_masks[0, 7] = 0
        context, valid = core.causal_delta(self.data)
        self.assertFalse(valid[1, 4])
        self.assertEqual(context[1, 4], 0)
        self.assertTrue(valid[1, 5:7].all())
        self.data.D[0] = True
        context, valid = core.causal_delta(self.data)
        self.assertFalse(valid[1].any())
        np.testing.assert_array_equal(context[1], 0)
        self.data.D[0] = False
        self.data.S2[0, 0] += 2
        self.assertFalse(core.causal_delta(self.data)[1][1].any())

    def test_normalization_has_no_heldout_dependence_and_no_target_normalization(self):
        train, dev = core.fold_rows(self.data, core.fold_plan(self.data), "fold0")
        before = core.fit_normalizer(self.data, train)
        unused = np.setdiff1d(np.arange(len(self.data.S)), train)
        self.data.S[unused] = 1e12
        self.data.A[unused] = -1e11
        self.data.S2[unused] = 1e10
        after = core.fit_normalizer(self.data, train)
        self.assertEqual(before, after)
        self.assertFalse(after["target_normalized"])
        self.assertNotIn("target_mean", after)
        self.assertEqual(set(after["train_cases"]), set(self.data.row_cases[train]))
        self.assertTrue(set(self.data.row_cases[dev]).isdisjoint(after["train_cases"]))

    def test_observed_only_stats_and_zero_history_after_centering(self):
        train = self.data.train_rows
        self.data.state_masks[1, 6] = 0
        self.data.S[1, 6] = 12345
        norm = core.fit_normalizer(self.data, train)
        observed = train[self.data.state_masks[train, 6] > .5]
        self.assertAlmostEqual(norm["mean"][6], float(self.data.S[observed, 6].astype(float).mean()))
        self.assertEqual(norm["observed_counts"][6], len(train) - 1)
        self.assertNotEqual(norm["mean"][20], 0)  # true history EEF displacement is nonzero
        zero = core.transform_features(self.data, train, "zero_history", norm)
        causal = core.transform_features(self.data, train, "causal_delta", norm)
        np.testing.assert_array_equal(zero[:, 20:27], 0)
        np.testing.assert_array_equal(zero[:, :20], causal[:, :20])
        self.assertEqual(zero[1, 6], 0)
        np.testing.assert_array_equal(causal[0, 20:27], 0)
        self.assertEqual(causal[1, 23], 0)  # unavailable gripper history is zero after normalization
        self.assertTrue(np.isfinite(causal).all())
        self.assertTrue(all(norm["scale"][i] == 1 for i in norm["constant_dimensions"]))

    def test_paired_initialization_is_exact_zero_residual_and_has_no_full_state_step(self):
        torch.manual_seed(3); first = core.ObjectH1(hidden=8, layers=2)
        torch.manual_seed(3); second = core.ObjectH1(hidden=8, layers=2)
        self.assertTrue(all(torch.equal(value, second.state_dict()[key]) for key, value in first.state_dict().items()))
        self.assertEqual(sum(p.numel() for p in first.parameters()), sum(p.numel() for p in second.parameters()))
        np.testing.assert_array_equal(first(torch.randn(17, 27)).detach().numpy(), np.zeros((17, 3)))
        self.assertFalse(hasattr(first, "step"))
        self.assertEqual(first.net[-1].out_features, 3)

    def test_case_balanced_sampling_is_reusable_between_arms_and_excludes_outer_cases(self):
        schedule = core.sample_schedule(self.data, self.data.train_rows, 1000, 16, 2)
        again = core.sample_schedule(self.data, self.data.train_rows, 1000, 16, 2)
        np.testing.assert_array_equal(schedule, again)
        self.assertEqual(schedule.shape, (1000, 16))
        self.assertEqual(schedule.dtype, np.int64)
        self.assertTrue(np.isin(schedule, self.data.train_rows).all())
        cases = self.data.row_cases[schedule.ravel()]
        self.assertAlmostEqual(float((cases == "case00").mean()), 1 / 16, delta=.01)
        with self.assertRaises(ValueError):
            core.sample_schedule(self.data, self.data.val_rows, 1, 8, 0)

    def test_case_rms_uses_one_root_after_equal_case_mse(self):
        rows = np.flatnonzero(np.isin(self.data.row_cases, ["case00", "case01"]))
        for episode in np.unique(self.data.eids[rows]):
            selected = np.flatnonzero(self.data.eids == episode)
            delta = .003 if self.data.row_cases[selected[0]] == "case00" else .004
            self.data.S[selected, 7] = .2 + delta * np.arange(len(selected))
            self.data.S2[selected, 7] = .2 + delta * (np.arange(len(selected)) + 1)
        norm = core.fit_normalizer(self.data, self.data.train_rows)
        result = core.evaluate_h1(core.ObjectH1(hidden=4, layers=1), self.data, rows,
                                  "zero_history", norm)
        value = result["learned"]["all"]["case_equal"]["obj_mm"]
        self.assertAlmostEqual(value, np.sqrt((3**2 + 4**2) / 2), places=4)
        self.assertNotAlmostEqual(value, 3.5, places=3)
        self.assertNotAlmostEqual(value, np.sqrt((12 * 3**2 + 6 * 4**2) / 18), places=3)
        self.assertEqual(result["learned"]["all"]["case_equal"]["cases"], 2)

    def test_scoring_support_and_baselines_include_resets_and_do_not_score_missing_targets(self):
        rows = self.data.train_rows
        norm = core.fit_normalizer(self.data, rows)
        zero_model = core.ObjectH1(hidden=4, layers=1)
        before = core.evaluate_h1(zero_model, self.data, rows, "causal_delta", norm)
        self.assertEqual(before["n_rows"], len(rows))
        self.assertLess(before["history_available_rows"], before["n_rows"])
        self.assertEqual(before["learned"], before["persistence"])
        prediction = core.predict_h1(zero_model, self.data, [0, 1], "causal_delta", norm)
        np.testing.assert_array_equal(prediction["previous_delta"][0], 0)
        np.testing.assert_allclose(prediction["previous_delta"][1], self.data.S[1, 7:10] - self.data.S[0, 7:10])
        self.data.next_masks[3, 7] = self.data.M[3, 7] = 0
        self.data.S2[3, 7] = np.nan
        result = core.evaluate_h1(zero_model, self.data, rows, "causal_delta", norm)
        self.assertEqual(result["unsupported_rows"], 1)
        self.assertEqual(result["motion_unknown_rows"], 1)
        for group in ("all", "moving", "stationary"):
            reports = [result[family][group] for family in ("learned", "persistence", "constant_delta")]
            self.assertEqual(len({r["query_identity"] for r in reports}), 1)
            self.assertEqual(len({r["windows"] for r in reports}), 1)
        empty = core.evaluate_h1(zero_model, self.data, [3], "zero_history", norm)
        for family in ("learned", "persistence", "constant_delta"):
            self.assertEqual(empty[family]["all"]["windows"], 0)
            self.assertIsNone(empty[family]["all"]["case_equal"]["obj_mm"])
            self.assertIsNone(empty[family]["stationary"]["false_motion"]["predicted_over_5mm"])

    def test_static_false_motion_is_raw_predicted_delta_and_no_eef_or_h8_score(self):
        norm = core.fit_normalizer(self.data, self.data.train_rows)
        result = core.evaluate_h1(ConstantDelta(), self.data, self.data.train_rows,
                                  "causal_delta", norm, batch_size=7)
        static = result["learned"]["stationary"]["false_motion"]
        self.assertEqual(static["predicted_over_1mm"], 1.)
        self.assertEqual(static["predicted_over_5mm"], 1.)
        self.assertEqual(static["predicted_over_10mm"], 0.)
        self.assertEqual(result["persistence"]["stationary"]["false_motion"]["predicted_over_1mm"], 0.)
        encoded = json.dumps(result, allow_nan=False)
        self.assertNotIn("eef_mm", encoded)
        self.assertNotIn("H8", encoded)


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
