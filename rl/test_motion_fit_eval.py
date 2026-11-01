"""Moving/stationary diagnostic strata use identical complete windows."""
import unittest

import numpy as np
import torch

from constrained_fit_core import evaluate_model
from test_constrained_fit_core import Analytic, fit_data


class MotionEvaluationTests(unittest.TestCase):
    def dataset(self):
        data = fit_data()
        for episode in np.unique(data.eids):
            value = np.asarray([.1, .2, .3], np.float32)
            for time, row in enumerate(np.flatnonzero(data.eids == episode)):
                data.S[row, 7:10] = value
                value = value + (np.asarray([.003, 0, 0], np.float32) if time < 2 else 0)
                data.S2[row, 7:10] = value
        return data

    def test_motion_partition_and_matched_persistence(self):
        data = self.dataset()
        result = evaluate_model(Analytic(), data, data.train_rows)
        for horizon, expected in ((1, (4, 20)), (8, (4, 6))):
            row = result[f"H{horizon}"]
            learned, base = row["learned"], row["persistence"]
            self.assertEqual(learned["moving"]["windows"], expected[0])
            self.assertEqual(learned["stationary"]["windows"], expected[1])
            self.assertEqual(sum(expected), row["n_windows"])
            for group in ("all", "moving", "stationary"):
                self.assertEqual(learned[group]["windows"], base[group]["windows"])
                self.assertEqual(learned[group]["case_equal"]["cases"], base[group]["case_equal"]["cases"])
            self.assertEqual(base["stationary"]["case_equal"]["obj_mm"], 0)
            self.assertGreater(learned["stationary"]["case_equal"]["obj_mm"], 0)
            self.assertGreater(base["moving"]["case_equal"]["obj_mm"], 0)

    def test_absent_stationary_evidence_is_not_a_zero_error(self):
        data = self.dataset()
        # First transition of each episode has actual movement.
        rows = np.flatnonzero(np.r_[True, data.eids[1:] != data.eids[:-1]])
        result = evaluate_model(Analytic(), data, rows, horizons=(1,))
        for family in ("learned", "persistence"):
            group = result["H1"][family]["stationary"]
            self.assertEqual(group["windows"], 0)
            self.assertEqual(group["case_equal"]["cases"], 0)
            self.assertIsNone(group["case_equal"]["obj_mm"])

    def test_unreadable_object_window_is_neither_moving_nor_stationary(self):
        data = self.dataset()
        data.M[0, 7:10] = 0
        result = evaluate_model(Analytic(), data, data.train_rows)
        for horizon in ("H1", "H8"):
            row = result[horizon]
            self.assertEqual(row["motion_unknown_windows"], 1)
            self.assertEqual(row["motion_readable_windows"], row["n_windows"] - 1)
            for family in ("learned", "persistence"):
                grouped = row[family]
                self.assertEqual(grouped["moving"]["windows"] + grouped["stationary"]["windows"],
                                 row["motion_readable_windows"])


if __name__ == "__main__":
    torch.set_num_threads(1)
    unittest.main()
