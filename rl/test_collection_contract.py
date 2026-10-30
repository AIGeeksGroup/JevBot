"""Collection/goal regressions without a simulator, GPU or VLM weights."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import collect_transitions as collect
from policy_loading import load_collection_policy
from world_state_contract import STATE_CONTRACT, bind_goal, episode_uid, single_relation


class Object:
    object_state_type = "object"
    is_fixture = False

    def __init__(self, xyz):
        self.xyz = np.asarray(xyz, float)

    def get_geom_state(self):
        return {"pos": self.xyz}


SPEC = {"predicate": "on", "object": "correct_bowl", "target": "plate",
        "target_kind": "object", "goal_offset": [0., 0., 0.]}


class FakeEnv:
    last = None

    def __init__(self, **kw):
        self.__class__.last = self
        self.closed = False
        self.actions = []
        self.questions = []

    def load_inits(self, task):
        return [np.asarray([i], float) for i in range(5)]

    def set_init_state(self, state, apply_now=True):
        self.init = state

    def reset(self, task, seed):
        self.t = 0
        return {}

    def world_state_goal_spec(self):
        return SPEC.copy()

    def world_state(self):
        state = np.arange(13, dtype=float) / 10
        state[7] += self.t * .01
        return state, np.ones(13)

    def world_state_contact(self):
        return self.t > 0, True

    def step(self, action):
        self.actions.append(np.asarray(action))
        self.t += 1
        return {}, 0., self.t == 2, {"success": False, "truncated": self.t == 2}

    def close(self):
        self.closed = True


class CollectionTests(unittest.TestCase):
    def test_bddl_identity_overrides_interest_order(self):
        env = types.SimpleNamespace(
            parsed_problem={"goal_state": [["On", "correct_bowl", "plate"]]},
            object_states_dict={"wrong_bowl": Object([9, 9, 9]),
                                "correct_bowl": Object([.2, .3, .4]), "plate": Object([.5, .6, .7])})
        spec, anchor, goal = bind_goal(env, [0, 0, .03])
        self.assertEqual(spec["object"], "correct_bowl")
        np.testing.assert_allclose(goal, [.5, .6, .73])
        env.object_states_dict["plate"].xyz[:] = 20
        np.testing.assert_allclose(anchor, [.5, .6, .7])  # copy, not a mutable sim view

    def test_no_silent_compound_or_drawer_proxy(self):
        for goals in [[["Open", "drawer"]], [["On", "a", "b"], ["On", "c", "d"]]]:
            with self.assertRaises(ValueError):
                single_relation({"goal_state": goals})

    def test_explicit_init_cannot_be_renamed_by_seed(self):
        a = episode_uid(b"same bddl", np.arange(5), 1, SPEC)
        b = episode_uid(b"same bddl", np.arange(5), 9999, SPEC)
        self.assertEqual(a, b)
        changed = dict(SPEC, goal_offset=[0., 0., .04])
        self.assertEqual(a, episode_uid(b"same bddl", np.arange(5), 1, changed))
        self.assertNotEqual(a, episode_uid(b"same bddl", np.arange(5) + 1, 1, SPEC))
        self.assertNotEqual(episode_uid(b"bddl", None, 1, SPEC), episode_uid(b"bddl", None, 2, SPEC))

    def test_unmerged_adapter_cannot_use_plain_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / "decision_config.json").write_text(json.dumps({"lora_merged": False}))
            with self.assertRaisesRegex(ValueError, "Unmerged LoRA"):
                load_collection_policy(p)

    def test_random_collection_is_independent_of_vlm(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "task.bddl").write_text("fake bddl for case identity")
            scheme = root / "scheme.json"
            scheme.write_text(json.dumps({"horizon": 8, "n_bins": 3,
                                          "reps": [[-.1, 0., .1]] * 6}))
            out = root / "data.npz"
            argv = ["collect", "--random", "--scheme", str(scheme), "--bddl-dir", str(root),
                    "--tasks", "task", "--init-dir", str(root), "--episodes", "2", "--out", str(out),
                    "--goal-offset", "0", "0", "0"]
            with patch.object(collect, "LiberoRLEnv", FakeEnv), patch.object(sys, "argv", argv), \
                    patch("policy_loading.load_collection_policy", side_effect=AssertionError("VLM must not load")), \
                    contextlib.redirect_stdout(io.StringIO()):
                collect.main()
            with np.load(out) as d:
                self.assertEqual(str(d["state_contract"]), STATE_CONTRACT)
                self.assertEqual(d["states"].shape, (4, 13))
                self.assertEqual(len(set(d["episode_uids"].tolist())), 2)
                self.assertTrue(d["contact_valid"].all())
                self.assertTrue(d["next_contact_flags"].all())
                self.assertTrue(d["episode_truncated"].all())
            self.assertTrue(FakeEnv.last.closed)
            for action in FakeEnv.last.actions:
                self.assertEqual(action.shape, (7,))
                self.assertTrue(np.isin(action[:6], [-1, 0, 1]).all())

    def test_vlm_collection_uses_native_forward_and_tuple_counts(self):
        import torch

        class VLM:
            def prepare(self, rows):
                return types.SimpleNamespace(counts=(3,) * 7)

            def __call__(self, batch):
                logits = torch.zeros(7, 255)
                logits[:, 1] = 10
                return logits

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "task.bddl").write_text("task")
            scheme = root / "scheme.json"
            scheme.write_text(json.dumps({"horizon": 8, "n_bins": 3, "reps": [[-.1, 0, .1]] * 6}))
            out = root / "bc.npz"
            argv = ["collect", "--ckpt", str(root), "--scheme", str(scheme), "--bddl-dir", str(root),
                    "--tasks", "task", "--init-dir", str(root), "--episodes", "1", "--out", str(out),
                    "--goal-offset", "0", "0", "0"]
            with patch.object(collect, "LiberoRLEnv", FakeEnv), patch.object(sys, "argv", argv), \
                    patch("policy_loading.load_collection_policy", return_value=(VLM(), {"loader": "fixture"})), \
                    patch("rl_common.rows_for_obs", return_value=[]), contextlib.redirect_stdout(io.StringIO()):
                collect.main()
            with np.load(out) as d:
                np.testing.assert_array_equal(d["actions"], np.ones((2, 7), dtype=np.int64))

    def test_eval_complete_checkpoint_reuses_audited_collection_loader(self):
        import eval_vla

        fixture = types.SimpleNamespace(device_name="cpu")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "decision_config.json").write_text("{}")
            provenance = {"loader": "decision_deployment.load_rl_model"}
            with patch("policy_loading.load_collection_policy",
                       return_value=(fixture, provenance)) as loader:
                model, mode, base = eval_vla.load_eval_model(str(root), None, "cpu")
        self.assertIs(model, fixture)
        self.assertEqual(mode, "complete_checkpoint:decision_deployment.load_rl_model")
        self.assertEqual(base, str(root))
        loader.assert_called_once_with(str(root), "cpu")

    def test_prototype_goal_metadata_is_preserved_in_dynamics_data(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "task.bddl").write_text("task")
            scheme = root / "scheme.json"
            scheme.write_text(json.dumps({"horizon": 8, "n_bins": 3,
                                          "reps": [[-.1, 0., .1]] * 6}))
            representation = {"kind": "success_offset_prototypes_v1",
                              "offsets_m": [[0., 0., .01 * i] for i in range(5)],
                              "count": 5, "source": "fixture"}
            calibration = {"state_contract": STATE_CONTRACT, "task": "task",
                           "goal_spec": dict(SPEC, goal_representation=representation),
                           "calibration_episode_uids": ["external_calibration_case"]}
            goal_path = root / "goal.json"
            goal_path.write_text(json.dumps(calibration))
            out = root / "prototype.npz"
            argv = ["collect", "--random", "--scheme", str(scheme), "--bddl-dir", str(root),
                    "--tasks", "task", "--init-dir", str(root), "--episodes", "1", "--out", str(out),
                    "--goal-calibration", str(goal_path)]
            with patch.object(collect, "LiberoRLEnv", FakeEnv), patch.object(sys, "argv", argv), \
                    contextlib.redirect_stdout(io.StringIO()):
                collect.main()
            with np.load(out, allow_pickle=False) as data:
                saved = json.loads(str(data["goal_specs_json"]))["task"]
                self.assertEqual(saved["goal_representation"], representation)
                self.assertEqual(data["calibration_episode_uids"].tolist(), ["external_calibration_case"])


if __name__ == "__main__":
    unittest.main()
