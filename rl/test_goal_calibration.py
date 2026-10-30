"""Pure fixture tests: python -B rl/test_goal_calibration.py"""
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
import calibrate_bptt_goal as goal


def write_fixture(path, heights=(0.07, 0.072, 0.5), successes=(True, True, False)):
    count = len(heights)
    old = np.array([0.01, 0.02, 0.03])
    spec = {"predicate": "on", "object": "block", "target": "support",
            "target_kind": "object", "goal_offset": old.tolist()}
    states = np.full((count * 2, 13), 0.5, dtype=np.float64)
    states[:, 10:13] += old
    nxt = states.copy()
    for e, height in enumerate(heights):
        nxt[e * 2 + 1, 7:10] = [0.5, 0.5, 0.5 + height]
        nxt[e * 2, 7:10] = [9., 9., 9.]  # Never use non-terminal source locations.
    flags = np.zeros(count * 2, dtype=bool)
    flags[1::2] = successes
    np.savez_compressed(path, schema_version=np.int64(3), state_contract=np.str_(goal.STATE_CONTRACT),
                        data_source=np.str_("libero"), tasks=np.array(["toy"]),
                        task_ids=np.zeros(count * 2, dtype=np.int64), goal_specs_json=np.str_(json.dumps({"toy": spec})),
                        states=states, next_states=nxt, state_masks=np.ones_like(states), next_state_masks=np.ones_like(nxt),
                        dones=np.tile([False, True], count), successes=flags,
                        episode_ids=np.repeat(np.arange(count), 2),
                        episode_uids=np.array([f"independent_case_{i}" for i in range(count)]))


class GoalTests(unittest.TestCase):
    def test_cli_median_uses_only_official_terminal_success_and_preserves_data(self):
        with tempfile.TemporaryDirectory(prefix="jev_goal_") as tmp:
            td = Path(tmp)
            source, target = td / "bc.npz", td / "goal.json"
            write_fixture(source)
            before = hashlib.sha256(source.read_bytes()).hexdigest()
            with patch.object(sys, "argv", ["calibrate", "--data", str(source), "--out", str(target)]), \
                    contextlib.redirect_stdout(io.StringIO()):
                goal.main()
            result = json.loads(target.read_text(encoding="utf-8"))
            np.testing.assert_allclose(result["goal_spec"]["goal_offset"], [0., 0., 0.071], atol=1e-9)
            self.assertEqual(result["successful_samples"], 2)
            self.assertEqual(result["calibration_episode_uids"], [f"independent_case_{i}" for i in range(3)])
            self.assertAlmostEqual(result["dispersion"]["p95_m"], 0.001)
            self.assertEqual(before, hashlib.sha256(source.read_bytes()).hexdigest())
            self.assertEqual(result["source_sha256"], before)

    def test_fewer_than_two_successful_cases_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="jev_goal_count_") as tmp:
            source = Path(tmp) / "bc.npz"
            write_fixture(source, successes=(True, False, False))
            with self.assertRaisesRegex(ValueError, "at least 2"):
                goal.calibrate(source)

    def test_dispersed_success_offsets_are_rejected(self):
        with tempfile.TemporaryDirectory(prefix="jev_goal_spread_") as tmp:
            source = Path(tmp) / "bc.npz"
            write_fixture(source, heights=(0.07, 0.27), successes=(True, True))
            with self.assertRaisesRegex(ValueError, "richer goal"):
                goal.calibrate(source)

    def test_dispersed_official_successes_can_be_explicit_prototypes(self):
        with tempfile.TemporaryDirectory(prefix="jev_goal_proto_") as tmp:
            source = Path(tmp) / "bc.npz"
            heights = (0.02, 0.04, 0.08, 0.10, 0.14)
            write_fixture(source, heights=heights, successes=(True,) * len(heights))
            result = goal.calibrate(source, representation="prototypes")
            representation = result["goal_spec"]["goal_representation"]
            self.assertEqual(result["calibration_schema_version"], 2)
            self.assertEqual(representation["kind"], "success_offset_prototypes_v1")
            self.assertEqual(representation["count"], 5)
            np.testing.assert_allclose(np.asarray(representation["offsets_m"])[:, 2], heights)
            self.assertGreater(result["dispersion"]["p95_m"], 0.03)

    def test_nonfinite_terminal_position_is_rejected(self):
        with tempfile.TemporaryDirectory(prefix="jev_goal_finite_") as tmp:
            source = Path(tmp) / "bc.npz"
            write_fixture(source, heights=(float("nan"), 0.07), successes=(True, True))
            with self.assertRaisesRegex(ValueError, "non-finite"):
                goal.calibrate(source)

    def test_calibration_exposes_physical_cases_not_rollout_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "bc.npz"
            write_fixture(source)
            with np.load(source, allow_pickle=False) as f:
                data = {k: f[k] for k in f.files}
            data['case_uids'] = np.array(['physical_a', 'physical_b', 'physical_c'])
            data['episode_uids'] = np.array(['rollout_a', 'rollout_b', 'rollout_c'])
            np.savez_compressed(source, **data)
            result = goal.calibrate(source)
            self.assertEqual(result['calibration_episode_uids'], data['case_uids'].tolist())
            self.assertEqual(result['calibration_rollout_uids'], data['episode_uids'].tolist())
            data['case_uids'][1] = data['case_uids'][0]
            np.savez_compressed(source, **data)
            with self.assertRaisesRegex(ValueError, 'independent physical'):
                goal.calibrate(source)


if __name__ == "__main__":
    unittest.main(verbosity=2)
