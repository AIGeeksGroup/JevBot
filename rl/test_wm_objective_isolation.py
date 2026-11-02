"""Behavioral checks for the registered WM objective-isolation experiment."""
from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
import tempfile
from pathlib import Path
import unittest

import numpy as np
import torch

from test_constrained_fit_core import fit_data
import wm_objective_isolation as iso
from wm_independent_replay import compare_states


class ObjectiveTests(unittest.TestCase):
    def tensors(self):
        state = torch.zeros(2, 13)
        action = torch.zeros(2, 7)
        target = torch.zeros(2, 13)
        target[:, :10] = 1
        masks = torch.ones(2, 13)
        weights = torch.as_tensor(iso.WEIGHTS)
        return state, action, target, masks, weights

    def test_object_only_uses_full_joint_denominator(self):
        model = iso.make_model("C_object_h1", hidden=8, layers=1)
        for parameter in model.parameters():
            torch.nn.init.zeros_(parameter)
        tensors = self.tensors()
        terms = iso.objective_terms(model, tensors, np.arange(2), np.asarray([0]), "C_object_h1")
        expected_denominator = float((tensors[3] * tensors[4]).sum())
        self.assertEqual(float(terms["denominator"]), expected_denominator)
        self.assertAlmostEqual(float(terms["total"]), 60/expected_denominator)
        self.assertAlmostEqual(float(terms["total"]), float(terms["h1_object"]))

    def test_A_B_C_share_architecture_and_D_has_registered_size(self):
        for arm in iso.ARMS:
            self.assertEqual(sum(p.numel() for p in iso.make_model(arm).parameters()), 20877)
        self.assertEqual(sum(p.numel() for p in iso.make_model("D_split_h1").parameters()), 21070)
        state = torch.randn(3, 13)
        delta = iso.make_model("D_split_h1")(state, torch.randn(3, 7), torch.empty(3, 0))
        torch.testing.assert_close(delta[:, 10:13], torch.zeros(3, 3))

    def test_gradient_diagnostics_reports_component_conflict(self):
        data = fit_data()
        tensors = tuple(torch.as_tensor(value, dtype=torch.float32) for value in
                        (data.S, data.A, data.S2, data.M, iso.WEIGHTS))
        result = iso.gradient_diagnostics(iso.make_model("B_joint_h1"), tensors, data.train_rows,
                                          "B_joint_h1")
        self.assertIn("eef:object", result["cosines"])
        self.assertEqual(result["moving_rows"] + result["stationary_rows"], len(data.train_rows))
        self.assertIsNone(iso.gradient_diagnostics(iso.make_model("C_object_h1"), tensors,
                                                   data.train_rows, "C_object_h1"))


class SplitAndSamplingTests(unittest.TestCase):
    def dataset(self):
        cases = tuple(f"train-{index:02d}" for index in range(16)) + ("validation",)
        return fit_data(length=9, cases=cases)

    def test_fold_order_is_hash_frozen_and_validation_excluded(self):
        data = self.dataset()
        groups, folds = iso.make_inner_folds(data)
        expected = iso.stable_case_order(data.row_cases[data.train_rows])
        self.assertEqual(groups["G0"] + groups["G1"], expected)
        self.assertEqual(set(folds["fold0"]["train_cases"]), set(groups["G0"]))
        self.assertNotIn("validation", groups["G0"] + groups["G1"])

    def test_seed_matched_sample_plan_is_reproducible_and_case_balanced(self):
        data = self.dataset()
        rows = data.train_rows
        starts = iso.eligible_starts(data, rows, 8)
        left = iso.make_sample_plan(data, rows, starts, steps=4, batch_size=32, seed=7,
                                    case_balanced=True)
        right = iso.make_sample_plan(data, rows, starts, steps=4, batch_size=32, seed=7,
                                     case_balanced=True)
        np.testing.assert_array_equal(left["rows"], right["rows"])
        np.testing.assert_array_equal(left["starts"], right["starts"])
        self.assertEqual(left["identity"], right["identity"])
        self.assertNotEqual(left["identity"], iso.make_sample_plan(
            data, rows, starts, steps=4, batch_size=32, seed=8, case_balanced=True)["identity"])

    def test_training_entry_rejects_validation_before_forward_evaluation(self):
        data = self.dataset()
        starts = iso.eligible_starts(data, data.train_rows, 8)
        samples = iso.make_sample_plan(data, data.train_rows, starts, steps=1, batch_size=2, seed=0)
        args = SimpleNamespace(batch_size=2, hidden=128, layers=2, lr=1e-3, device="cpu",
            wandb_project=None, wandb_entity=None, wandb_api_key_file=None)
        with tempfile.TemporaryDirectory() as temp, self.assertRaisesRegex(ValueError, "validation"):
            iso.train_entry(data, arm="B_joint_h1", seed=0, train_rows=data.val_rows,
                sample_plan=samples, eval_pools={"fit": data.val_rows}, folder=Path(temp)/"entry",
                args=args, steps=1)


def report(stationary, moving, improvement=.2):
    group = lambda value: {"windows": 20, "case_equal": {"cases": 2, "obj_mm": value, "eef_mm": 1.}}
    h1 = {"learned": {"all": group(moving), "moving": group(moving), "stationary": group(stationary)},
          "persistence": {"all": group(moving+10), "moving": group(moving+10), "stationary": group(0.)}}
    return {"primary": {"fit": {"H1": h1}}, "last_200_relative_improvement": improvement}


class DecisionTests(unittest.TestCase):
    def test_priority_prefers_3B_over_3A(self):
        reports = {}
        for prefix in (1, 2, 3):
            for seed in (0, 1, 2):
                reports[(prefix, seed, "A_joint_h1_h8")] = report(20, 10)
                reports[(prefix, seed, "B_joint_h1")] = report(15, 11)
                reports[(prefix, seed, "C_object_h1")] = report(8, 12)
        decision = iso.choose_branch(reports)
        self.assertEqual(decision["chosen_branch"], "3B")
        self.assertFalse(decision["original_validation_consulted"])

    def test_underfit_branch_only_after_stable_gain_fails(self):
        reports = {}
        for prefix in (1, 2, 3):
            for seed in (0, 1, 2):
                reports[(prefix, seed, "A_joint_h1_h8")] = report(3, 10, .2)
                reports[(prefix, seed, "B_joint_h1")] = report(3, 25, .2)
                reports[(prefix, seed, "C_object_h1")] = report(3, 25, .2)
        self.assertEqual(iso.choose_branch(reports)["chosen_branch"], "3C")


class ReplayTests(unittest.TestCase):
    def test_state_comparison_is_bit_exact_and_reports_difference(self):
        state = {"x": torch.tensor([1., 2.]), "y": torch.tensor(3.)}
        self.assertTrue(compare_states(state, deepcopy(state))["exact"])
        changed = deepcopy(state); changed["x"][0] += 1e-6
        result = compare_states(state, changed)
        self.assertFalse(result["exact"])
        self.assertGreater(result["max_abs_difference"], 0)

    def test_state_comparison_rejects_key_or_shape_changes(self):
        self.assertFalse(compare_states({"x": torch.zeros(1)}, {"y": torch.zeros(1)})["exact"])
        self.assertFalse(compare_states({"x": torch.zeros(1)}, {"x": torch.zeros(2)})["exact"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main(verbosity=2)
