"""Checks for bias/variance identity and causal TRAIN-only consistency audit."""
from __future__ import annotations

import unittest

import numpy as np

from test_constrained_fit_core import fit_data
import wm_objective_isolation as iso
import wm_residual_audit as audit


class ResidualTests(unittest.TestCase):
    def test_bias_variance_identity_and_units(self):
        errors = np.asarray([[.001, 0, 0], [.003, 0, 0]], float)
        result = audit.residual_decomposition(errors)
        self.assertAlmostEqual(result["rms_3d_mm"], np.sqrt(5), places=6)
        self.assertAlmostEqual(result["bias_norm_mm"], 2., places=6)
        self.assertAlmostEqual(result["demeaned_rms_3d_mm"], 1., places=6)
        self.assertLess(result["identity_error_m2"], 1e-15)
        self.assertAlmostEqual(result["bias_fraction"], .8)

    def test_missing_group_is_not_reported_as_zero_error(self):
        result = audit.residual_decomposition(np.zeros((2, 3)), np.zeros(2, bool))
        self.assertEqual(result["windows"], 0)
        self.assertIsNone(result["rms_3d_mm"])

    def test_stationary_false_motion_thresholds(self):
        predicted = np.asarray([[.002, 0, 0], [.012, 0, 0], [0, 0, 0]])
        actual = np.zeros_like(predicted)
        result = audit.false_motion_rates(predicted, actual)
        self.assertAlmostEqual(result["predicted_over_1mm"], 2/3)
        self.assertAlmostEqual(result["predicted_over_5mm"], 1/3)
        self.assertAlmostEqual(result["predicted_over_10mm"], 1/3)

    def test_causal_delta_resets_at_episode_boundary_and_broken_chain(self):
        data = fit_data()
        delta, valid = audit.causal_object_delta(data)
        self.assertFalse(valid[0]); self.assertFalse(valid[12]); self.assertFalse(valid[24])
        self.assertTrue(valid[1])
        data.S2[0, 0] += 1
        self.assertFalse(audit.causal_object_delta(data)[1][1])

    def test_nearest_neighbor_requires_exact_all7_action(self):
        cases = ("a", "b", "c", "d", "validation")
        data = fit_data(length=9, cases=cases)
        groups, folds = iso.make_inner_folds(data, expected=4)
        actions = np.zeros((len(data.S), 7), np.int64)
        ready = audit.nearest_neighbor_audit(data, actions, folds)
        self.assertTrue(any(row["status"] == "ready" for row in ready))
        self.assertTrue(all(not row["relaxed_matching_used"] for row in ready))
        # Unique action vectors remove every exact neighbor; the audit must not relax.
        actions = np.tile(np.arange(len(data.S))[:, None], (1, 7))
        missing = audit.nearest_neighbor_audit(data, actions, folds)
        self.assertTrue(all(row["status"] == "not_ready" for row in missing))


if __name__ == "__main__":
    unittest.main(verbosity=2)
