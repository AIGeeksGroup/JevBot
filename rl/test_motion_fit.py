"""CPU behavioral tests for a frozen TRAIN-only motion cohort and batch forwarding."""
from __future__ import annotations

from copy import deepcopy
import contextlib
import csv
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np

from constrained_fit_core import FitData
import motion_fit as motion


def fixture_data(length=12):
    cases = np.asarray(["train-a", "train-a", "train-b", "train-c", "train-d", "validation"])
    rates = [.005, .003, .004, .002, .0015, .1]
    states, following = [], []
    for rate in rates:
        state = np.zeros(13, np.float32)
        state[:3] = [.3, .2, .8]
        state[7:10] = [.2, .3, .8]
        state[10:13] = [.4, .3, .8]
        for step in range(length):
            nxt = state.copy()
            nxt[0] += .01
            nxt[7] += rate
            states.append(state.copy())
            following.append(nxt.copy())
            state = nxt
    n = len(states)
    eids = np.repeat(np.arange(len(cases)), length)
    done = np.zeros(n, bool)
    done[length-1::length] = True
    phase = np.tile(np.r_[np.zeros(2, np.int64), np.ones(1, np.int64), np.full(length-3,2,np.int64)], len(cases))
    return FitData(S=np.asarray(states), S2=np.asarray(following), A=np.zeros((n,7),np.float32),
        M=np.ones((n,13),np.float32), state_masks=np.ones((n,13),np.float32), next_masks=np.ones((n,13),np.float32),
        D=done, eids=eids, row_cases=cases[eids], episode_uids=np.asarray([f"ep-{i:02d}" for i in range(len(cases))]),
        episode_success=np.zeros(len(cases),bool), phase=phase,
        train_rows=np.flatnonzero(eids<5), val_rows=np.flatnonzero(eids==5),
        identity="synthetic-data-id", contract={}, scheme_fp="synthetic-scheme", case_plan_sha256="synthetic-plan-sha",
        source_hashes={"data_sha256":"synthetic-data-sha","scheme_sha256":"synthetic-scheme-sha"})


def selector():
    return {"case_count":3,"max_steps":12,"movement_mm":1.,"min_moving_steps":8,"min_excursion_mm":20.}


def group(eef, obj, windows=8):
    return {"windows":windows,"case_equal":{"cases":1,"eef_cases":1,"obj_cases":1,"eef_mm":eef,"obj_mm":obj}}


def fake_fit_result(steps):
    evaluated = {h:{"learned":{g:group(2.,3.) for g in ("all","moving","stationary")},
                    "persistence":{g:group(4.,1.) for g in ("all","moving","stationary")}}
                 for h in ("H1","H8")}
    return {"context":"none","seed":0,"steps":steps,"best_step":steps,"seconds":.1,"fit":evaluated}


class MotionCohortTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="jev_motion_")
        self.root = Path(self.tmp.name)
        self.data = fixture_data()
        self.config = selector()

    def tearDown(self):
        self.tmp.cleanup()

    def create(self):
        folder = self.root/"cohort"
        cohort = motion.create_cohort(self.data,self.config,folder)
        return folder,cohort

    def args(self, folder, out="run", **overrides):
        values = ["run","--data","unused.npz","--scheme","unused-scheme.json",
            "--case-plan","unused-case-plan.json","--reference-checkpoint","unused.pt",
            "--cohort",str(folder/"cohort.json"),"--out-dir",str(self.root/out),
            "--steps","7","--batch-size","4","--hidden","8","--layers","1",
            "--eval-every","1","--threads","1"]
        args = motion.parser().parse_args(values)
        for key,value in overrides.items():
            setattr(args,key,value)
        return args

    def invoke(self, args):
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
            return motion.main(args)

    def rewrite_cohort(self, path, cohort):
        cohort["cohort_identity"] = motion.identity({k:v for k,v in cohort.items() if k!="cohort_identity"})
        path.write_bytes(motion.encoded(cohort))

    def fake_child(self, captured):
        def child(argv):
            args = motion.fit.parser().parse_args(argv)
            captured.append(args)
            out = Path(args.out_dir)
            out.mkdir(parents=True,exist_ok=False)
            motion.fit.write_json(out/"summary.json",{"status":"complete","diagnostic_only":True,
                "gate_status":"not_evaluated","bptt_started":False,"results":[fake_fit_result(args.steps)]})
            return 0
        return child

    def test_selection_is_train_only_and_validation_poison_cannot_change_ranking(self):
        inventory,chosen = motion.select_cohort(self.data,self.config)
        self.assertEqual([r["episode_uid"] for r in chosen],["ep-00","ep-02","ep-03"])
        before = deepcopy((inventory,chosen))
        self.data.S[self.data.val_rows] = 1e6
        self.data.S2[self.data.val_rows] = -1e6
        self.assertEqual(motion.select_cohort(self.data,self.config),before)
        self.assertTrue(all(row["episode_uid"]!="ep-05" for row in inventory))

    def test_repeated_rollouts_count_as_one_case_and_nonrecovery_or_success_are_excluded(self):
        _,chosen = motion.select_cohort(self.data,self.config)
        self.assertEqual(len(set(r["case_uid"] for r in chosen)),3)
        self.assertNotIn("ep-01",[r["episode_uid"] for r in chosen])
        self.data.episode_success[4] = True
        self.data.phase[self.data.eids==1] = 0
        inventory,_ = motion.select_cohort(self.data,self.config)
        self.assertNotIn("ep-04",[r["episode_uid"] for r in inventory])
        self.assertNotIn("ep-01",[r["episode_uid"] for r in inventory])

    def test_insufficient_motion_strength_fails_before_creating_output(self):
        strong = {**self.config,"min_excursion_mm":10000.}
        with self.assertRaisesRegex(ValueError,"Insufficient"):
            motion.create_cohort(self.data,strong,self.root/"not-created")
        self.assertFalse((self.root/"not-created").exists())
        with self.assertRaises(ValueError):
            motion.validate_selector({**self.config,"min_moving_steps":13})

    def test_missing_pose_mask_never_increases_candidate_strength(self):
        self.data.M[0,7] = 0
        self.data.M[12,0] = 0
        inventory,chosen = motion.select_cohort(self.data,{**self.config,"min_excursion_mm":15.})
        bad = next(row for row in inventory if row["episode_uid"]=="ep-00")
        self.assertFalse(bad["complete_pose_evidence"])
        self.assertFalse(bad["eligible"])
        self.assertEqual(bad["valid_pose_rows"],11)
        self.assertEqual([row["episode_uid"] for row in chosen],["ep-02","ep-03","ep-04"])

    def test_cohort_and_all_child_plans_are_bound_and_recomputed(self):
        folder,cohort = self.create()
        loaded,plans = motion.validate_cohort(self.data,folder/"cohort.json")
        self.assertEqual(loaded,cohort)
        self.assertEqual(len(plans),3)
        for entry,path in zip(cohort["selected"],plans):
            self.assertEqual(entry["plan_sha256"],motion.digest(path))
        changed = deepcopy(cohort)
        changed["selected"][1]["case_uid"] = changed["selected"][0]["case_uid"]
        self.rewrite_cohort(folder/"cohort.json",changed)
        with self.assertRaisesRegex(ValueError,"recomputation"):
            motion.validate_cohort(self.data,folder/"cohort.json")

    def test_tampered_later_plan_fails_before_first_child_or_output(self):
        folder,cohort = self.create()
        path = folder/cohort["selected"][2]["plan_path"]
        plan = json.loads(path.read_text(encoding="utf-8"))
        plan["fit_rows"] = plan["fit_rows"][1:]
        path.write_bytes(motion.encoded(plan))
        with mock.patch.object(motion.fit,"main") as child:
            with self.assertRaisesRegex(ValueError,"hash"):
                motion.run_cohort(self.args(folder),self.data)
        child.assert_not_called()
        self.assertFalse((self.root/"run").exists())

    def test_inventory_tamper_and_identity_changes_are_rejected(self):
        folder,_ = self.create()
        p = folder/"inventory.json"
        payload = json.loads(p.read_text(encoding="utf-8"))
        payload["candidates"][0]["object_moving_steps"] = 999
        p.write_bytes(motion.encoded(payload))
        with self.assertRaisesRegex(ValueError,"inventory hash"):
            motion.validate_cohort(self.data,folder/"cohort.json")
        self.data.identity = "changed-dataset"
        with self.assertRaisesRegex(ValueError,"data_identity"):
            motion.validate_cohort(self.data,folder/"cohort.json")

    def test_external_or_parent_plan_paths_are_refused(self):
        folder,cohort = self.create()
        for name in ("../outside.json","/outside.json",r"C:\outside.json",r"plans\case-01.json"):
            with self.subTest(name=name):
                changed = deepcopy(cohort)
                changed["selected"][0]["plan_path"] = name
                self.rewrite_cohort(folder/"cohort.json",changed)
                with self.assertRaises(ValueError):
                    motion.validate_cohort(self.data,folder/"cohort.json")
                with self.assertRaises(ValueError):
                    motion.safe_child(folder,name)

    def test_existing_directories_are_never_overwritten(self):
        existing = self.root/"existing"
        existing.mkdir()
        (existing/"sentinel").write_text("keep",encoding="utf-8")
        with self.assertRaisesRegex(ValueError,"already exists"):
            motion.create_cohort(self.data,self.config,existing)
        folder,_ = self.create()
        with self.assertRaisesRegex(ValueError,"already exists"):
            motion.run_cohort(self.args(folder,out="existing"),self.data)
        self.assertEqual((existing/"sentinel").read_text(),"keep")

    def test_batch_forwards_only_none_seed_zero_and_exports_group_deltas(self):
        folder,cohort = self.create()
        captured=[]
        args=self.args(folder,wandb_project="fake-project",wandb_api_key_file="fake-new-key-path")
        with mock.patch.object(motion.fit,"main",side_effect=self.fake_child(captured)):
            result=motion.run_cohort(args,self.data)
        self.assertEqual(result["status"],"complete")
        self.assertTrue(result["independent_fits"])
        self.assertFalse(result["shared_model"])
        self.assertEqual(len(result["results"]),3)
        for index,child in enumerate(captured,1):
            self.assertEqual(child.contexts,["none"])
            self.assertEqual(child.seeds,[0])
            self.assertEqual(child.steps,7)
            self.assertEqual(child.wandb_run_prefix,f"wm-motion-fit-case{index:02d}")
            self.assertEqual(child.wandb_api_key_file,"fake-new-key-path")
        out=self.root/"run"
        with (out/"metrics.csv").open(encoding="utf-8") as handle:
            rows=list(csv.DictReader(handle))
        self.assertEqual(len(rows),18)
        self.assertEqual({row["group"] for row in rows},{"all","moving","stationary"})
        self.assertTrue(all(float(row["delta_eef_mm"])==-2 and float(row["delta_object_mm"])==2 for row in rows))
        self.assertEqual(json.loads((out/"cohort.json").read_text()),cohort)
        self.assertEqual(motion.validate_cohort(self.data,out/"cohort.json")[0],cohort)

    def test_child_failure_is_recorded_and_remaining_cases_are_not_started(self):
        folder,_=self.create()
        captured=[]
        child=self.fake_child(captured)
        def fail_second(argv):
            if len(captured)==1:
                raise RuntimeError("synthetic child failure")
            return child(argv)
        with mock.patch.object(motion.fit,"main",side_effect=fail_second) as called:
            with self.assertRaisesRegex(RuntimeError,"synthetic"):
                motion.run_cohort(self.args(folder),self.data)
        summary=json.loads((self.root/"run/summary.json").read_text())
        self.assertEqual(summary["status"],"failed")
        self.assertEqual(summary["failed_case_index"],2)
        self.assertEqual(len(summary["results"]),1)
        self.assertEqual(called.call_count,2)
        self.assertFalse((self.root/"run/case-03").exists())

    def test_cli_invalid_budget_and_existing_output_fail_before_loading_or_child(self):
        folder,_=self.create()
        base=["run","--data","x","--scheme","x","--case-plan","x","--reference-checkpoint","x",
              "--cohort",str(folder/"cohort.json"),"--out-dir",str(self.root/"newrun")]
        with mock.patch.object(motion,"load_fit_data") as load,mock.patch.object(motion.fit,"main") as child:
            for extra in (["--steps","0"],["--lr","nan"],["--contexts","state_delta"],["--seeds","1"]):
                with self.subTest(extra=extra),self.assertRaises(SystemExit):
                    self.invoke(base+extra)
            load.assert_not_called(); child.assert_not_called()
        (self.root/"newrun").mkdir()
        with mock.patch.object(motion,"load_fit_data") as load,self.assertRaises(SystemExit):
            self.invoke(base)
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
