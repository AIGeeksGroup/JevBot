"""Offline regressions using synthetic evidence; no GPU, robot or paid requests."""
import ast
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from handoff_common import limit_threads, read, write, sha
limit_threads()
from b1_runtime_contract import (compare_answers, configure_cpu_renderer, context, control_frames,
    control_protocol, require_acceptance, require_model_output_check, validate_distribution, validate_clock,verify_weight_receipt)
from golden_model_check import run_suite
from b1_acceptance_pipeline import reserve_log_directory

PACKAGE = Path(__file__).resolve().parents[1]


class RepairTests(unittest.TestCase):
    def setUp(self):
        test_base = os.environ.get("B1_TEST_TEMP_DIR")
        if test_base:Path(test_base).mkdir(parents=True,exist_ok=True)
        self.temp = tempfile.TemporaryDirectory(prefix="b1-amd-repair-",dir=test_base)
        self.root = Path(self.temp.name) / "run"
        self.pkg = Path(self.temp.name) / "package"
        self.root.mkdir(); (self.pkg / "shared").mkdir(parents=True)
        for name, value in {"source_hashes.json": {}, "model_server_snapshot.json": {"pid": 123},
                            "model_service_source_snapshot.json": {"sha256": "test-source"},
                            "CONTROL_PROTOCOL.json": control_protocol("fixed-0.96"),
                            "MIGRATION_PROVENANCE.json": {"package": str(self.pkg)}}.items():
            write(self.root / name, value)
        shutil.copy2(PACKAGE / "original_runtime/baseline1_exact_query_cache.py", self.root)
        answer = validate_distribution([.8, .2], ["positive", "negative"])
        self.cases = [dict(state={"case": i}, questions={"x": dict(instructions="test", criteria={"positive": "p", "negative": "n"})},
                           expected_answers={"x": dict(choice=answer["choice"], confidence=answer["confidence"])}) for i in range(18)]
        write(self.pkg / "shared/model_golden_queries.json", {"cases": self.cases})

    def tearDown(self):
        self.temp.cleanup()

    def request(self, state, questions, timeout):
        return {"answers": {"x": validate_distribution([.8, .2], list(questions["x"]["criteria"]))}}

    def numeric(self):
        return run_suite(self.root, self.pkg, self.request)

    def accepted_fixture(self):
        self.numeric()
        bindings = []
        for i in range(80):
            path = self.root / "binding_validation" / f"task_{i:03d}" / "result.json"
            write(path, {"binding_pass": True})
            bindings.append(dict(task_index=i, result_sha256=sha(path)))
        write(self.root / "BINDING_PASS.json", dict(status="PASS", conditions=80, receipts=bindings))
        cases = []
        audits = []
        for i in [10, 50, 42, 5, 0]:
            folder = self.root / "runtime_validation" / f"task_{i:03d}"
            result = dict(success=False, worker_threads=1, failure_category="decision_limit",
                          mujoco_warnings={}, metadata={"control_clock": "fixed-0.96"})
            write(folder / "result.json", result)
            cases.append(dict(task_index=i, output=str(folder), result=dict(result, queue_observed_wall_seconds=1.),
                              result_sha256=sha(folder / "result.json")))
            audits.append(dict(task_index=i, status="PASS", goal_atoms_match=True, success=False, native_success=False))
        write(self.root / "runtime_validation/COMPLETE.json", dict(status="PASS", case_count=5, cases=cases, context=context(self.root)))
        write(self.root / "AMD_INDEPENDENT_AUDIT_PASS.json", dict(status="PASS", source_hashes_sha256=context(self.root)["source_hashes_sha256"], cases=audits))
        write(self.root / "runtime_validation/task_000/VIDEO_QA_PASS.json", dict(status="PASS", gpu_used=False))
        evidence = require_acceptance(self.root)
        write(self.root / "AMD_ACCEPTANCE_PASS.json", dict(schema=2, status="PASS", evidence=evidence))

    def test_cpu_renderer_defaults_before_mujoco(self):
        with patch.dict(os.environ, {}, clear=True):
            configure_cpu_renderer()
            self.assertEqual(os.environ["MUJOCO_GL"], "osmesa")
            self.assertEqual(os.environ["PYOPENGL_PLATFORM"], "osmesa")
            self.assertEqual(os.environ["ROCR_VISIBLE_DEVICES"], "")

    def test_conflicting_renderer_stops_with_actionable_error(self):
        with patch.dict(os.environ, {"MUJOCO_GL": "egl", "PYOPENGL_PLATFORM": "osmesa"}, clear=True):
            with self.assertRaisesRegex(RuntimeError, "fresh CPU shell"):
                configure_cpu_renderer()

    def test_fixed_clock_invariant_to_hardware_and_cache_latency(self):
        for seconds in [0, .0001, .2, .5, .96, 1.5, 20]:
            self.assertEqual(control_frames(seconds, .002, control_protocol("fixed-0.96")), 60)

    def test_new_run_defaults_to_fixed_clock_without_extra_permission_flag(self):
        root=Path(self.temp.name)/'default'
        result=subprocess.run([sys.executable,'-X','utf8',str(PACKAGE/'tools/prepare_run.py'),
             '--baseline','1','--run-root',str(root)],capture_output=True)
        self.assertEqual(result.returncode,0,result.stderr.decode(errors='replace'))
        self.assertEqual(read(root/'CONTROL_PROTOCOL.json')['mode'],'fixed-0.96')
        self.assertTrue(read(root/'CONTROL_PROTOCOL.json')['new_protocol'])

    def test_latency_clock_preserves_original_formula(self):
        for n in range(2000):
            seconds = n / 997
            self.assertEqual(control_frames(seconds, .002, control_protocol("latency-v6")), max(1, min(int(round(seconds/.016)),60)))

    def test_no_nan_duration_or_changed_budget(self):
        with self.assertRaises(RuntimeError): control_frames(float("nan"), .002, control_protocol("latency-v6"))
        with self.assertRaises(RuntimeError): control_frames(1., .001, control_protocol("latency-v6"))
        changed = control_protocol("latency-v6"); changed["max_decisions"] = 101
        with self.assertRaises(RuntimeError): validate_clock(changed)

    def test_unique_retry_logs_even_same_run_and_phase(self):
        self.assertNotEqual(reserve_log_directory(self.root), reserve_log_directory(self.root))

    def test_native_probability_argmax_order_and_confidence(self):
        result = validate_distribution([.5,.5], ["z-first","a-second"])
        self.assertEqual(result["choice"], "z-first")
        self.assertEqual(result["confidence"], 0)

    def test_verified_checkpoint_metadata_and_runtime_drift_stop_before_model_load(self):
        checkpoint=Path(self.temp.name)/"checkpoint";checkpoint.mkdir()
        names=[f"model-{i:05d}-of-00011.safetensors" for i in range(1,12)]+["readout.safetensors"]
        for name in names:(checkpoint/name).write_bytes(b"synthetic-not-a-real-weight")
        for name in ["jev_fp4.py","handoff_fp4_scale_decode.py","decision_config.json"]:(checkpoint/name).write_text("{}")
        expected={name:sha(checkpoint/name) for name in names+["decision_config.json"]}
        write(checkpoint/"CHECKSUMS.json",expected)
        write(checkpoint/"AMD_RUNTIME_PATCH.json",dict(patched_runtime_sha256=sha(checkpoint/"jev_fp4.py"),helper_sha256=sha(checkpoint/"handoff_fp4_scale_decode.py")))
        write(checkpoint/"WEIGHT_VERIFICATION.json",dict(status="PINNED_WEIGHT_HASHES_VERIFIED",
             weights={n:dict(sha256=expected[n],size=(checkpoint/n).stat().st_size,mtime_ns=(checkpoint/n).stat().st_mtime_ns) for n in names},
             runtime_patch_sha256=sha(checkpoint/"AMD_RUNTIME_PATCH.json")))
        verify_weight_receipt(checkpoint)
        for name in [names[0],"jev_fp4.py","decision_config.json"]:
            file=checkpoint/name;old=file.read_bytes();stat=file.stat();file.write_bytes(old+b" ")
            with self.assertRaises(RuntimeError):verify_weight_receipt(checkpoint)
            file.write_bytes(old);os.utime(file,ns=(stat.st_atime_ns,stat.st_mtime_ns))
            verify_weight_receipt(checkpoint)

    def test_invalid_probabilities_cannot_be_clipped_into_valid_answers(self):
        for values in [[math.nan,.5], [math.inf,0], [-.1,1.1], [.2,.3], [.5]]:
            with self.assertRaises(ValueError): validate_distribution(values, ["a","b"])

    def test_nonfinite_native_confidence_is_still_a_fault(self):
        answer=self.request({},self.cases[0]['questions'],120)['answers']
        answer['x']['confidence']=math.nan
        with self.assertRaisesRegex(ValueError,'Non-finite'):
            compare_answers(self.cases[0],answer,answer,answer)

    def test_all_18_pass_with_36_real_and_18_cached(self):
        proof = self.numeric()
        self.assertEqual((len(proof["cases"]),proof["http_requests"],proof["cache_hits"]),(18,36,18))
        require_model_output_check(self.root)

    def test_cross_device_confidence_drift_is_diagnostic_and_does_not_block(self):
        def drift(state, questions, timeout):
            values = [.81,.19] if state["case"] == 12 else [.8,.2]
            return {"answers":{"x":validate_distribution(values,list(questions["x"]["criteria"]))}}
        proof=run_suite(self.root,self.pkg,drift)
        self.assertEqual(len(proof['cases']),18)
        self.assertGreater(proof['cases'][12]['old_confidence_max_difference'],.001)
        require_model_output_check(self.root)
        self.assertFalse((self.root/'MODEL_OUTPUT_CHECK_FAILED.json').exists())
        self.assertTrue((self.root/"golden_model_validation/case_17_http_2.json").exists())

    def test_golden_attempt_cannot_overwrite_saved_fault_or_proof(self):
        self.numeric()
        with self.assertRaises(FileExistsError): self.numeric()

    def test_legacy_choice_and_repeat_differences_are_not_interface_errors(self):
        count=[0]
        def different(state,questions,timeout):
            count[0]+=1
            values=[.2,.8] if count[0]%2 else [.3,.7]
            return {'answers':{'x':validate_distribution(values,list(questions['x']['criteria']))}}
        proof=run_suite(self.root,self.pkg,different)
        self.assertFalse(proof['cases'][0]['choice_match'])
        self.assertGreater(proof['cases'][0]['repeat_confidence_max_difference'],.00001)
        require_model_output_check(self.root)

    def test_malformed_model_output_still_saves_fault_and_blocks(self):
        def malformed(state,questions,timeout):
            return {'answers':{'x':dict(choice='positive',confidence=1.,probabilities={'positive':1.1,'negative':-.1})}}
        with self.assertRaises(ValueError):run_suite(self.root,self.pkg,malformed)
        self.assertTrue((self.root/'MODEL_OUTPUT_CHECK_FAILED.json').exists())
        self.assertFalse((self.root/'cache_service_proof.json').exists())
        with self.assertRaisesRegex(RuntimeError,'interface failure'):require_model_output_check(self.root)

    def test_stale_source_or_model_proof_stops(self):
        self.numeric()
        for name in ["source_hashes.json","model_server_snapshot.json","CONTROL_PROTOCOL.json"]:
            original=(self.root/name).read_bytes()
            (self.root/name).write_bytes(original+b" ")
            with self.assertRaises(RuntimeError):require_model_output_check(self.root)
            (self.root/name).write_bytes(original)

    def test_pass_label_cannot_replace_failing_probability_receipt(self):
        self.numeric(); path=self.root/"golden_model_validation/case_00.json"
        v=read(path);v["first"]["x"]["confidence"]+=.02;write(path,v)
        p=read(self.root/"cache_service_proof.json");p["cases"][0]["receipt_sha256"]=sha(path)
        write(self.root/"cache_service_proof.json",p)
        with self.assertRaises(ValueError):require_model_output_check(self.root)

    def test_missing_cases_or_altered_integrity_policy_stop(self):
        self.numeric();path=self.root/"cache_service_proof.json";original=read(path)
        for field,value in [("cases",original["cases"][:1]),("check_policy","silently_skipped_integrity")]:
            p=dict(original);p[field]=value;write(path,p)
            with self.assertRaises(RuntimeError):require_model_output_check(self.root)
        write(path,original)

    def test_valid_failure_scores_do_not_require_success_to_accept(self):
        self.accepted_fixture();require_acceptance(self.root,require_final=True)

    def test_historical_latency_clock_cannot_start_new_formal_release(self):
        self.accepted_fixture()
        write(self.root/'CONTROL_PROTOCOL.json',control_protocol('latency-v6'))
        with self.assertRaisesRegex(RuntimeError,'historical diagnosis only'):
            require_acceptance(self.root,require_final=True)

    def test_diagnostic_only_complete_cannot_start_formal(self):
        self.accepted_fixture();path=self.root/"runtime_validation/COMPLETE.json"
        v=read(path);v["status"]="DIAGNOSTIC_COMPLETE";write(path,v)
        with self.assertRaises(RuntimeError):require_acceptance(self.root,require_final=True)

    def test_altered_result_binding_or_native_score_stops(self):
        self.accepted_fixture()
        paths=[self.root/"runtime_validation/task_010/result.json",self.root/"binding_validation/task_079/result.json",self.root/"AMD_INDEPENDENT_AUDIT_PASS.json"]
        for path in paths:
            original=path.read_bytes();path.write_bytes(original+b" ")
            with self.assertRaises(RuntimeError):require_acceptance(self.root,require_final=True)
            path.write_bytes(original)

    def test_unresolved_infrastructure_fault_cannot_be_hidden_by_marker(self):
        self.accepted_fixture();write(self.root/"ACCEPTANCE_FAULT.json",{"error":"saved test failure"})
        with self.assertRaises(RuntimeError):require_acceptance(self.root,require_final=True)

    def test_generated_profiles_compile_preserve_solver_and_actuator_math(self):
        for mode in ("latency-v6","fixed-0.96"):
            root=Path(self.temp.name)/mode
            argv=[sys.executable,"-X","utf8",str(PACKAGE/"tools/prepare_run.py"),"--baseline","1","--run-root",str(root),"--control-clock",mode]
            if mode=="fixed-0.96":argv.append("--acknowledge-new-control-protocol")
            generated_process=subprocess.run(argv,capture_output=True)
            self.assertEqual(generated_process.returncode,0,generated_process.stderr.decode(errors='replace'))
            for path in list(root.glob("*.py"))+list((root/"source").glob("*.py")):
                ast.parse(path.read_text())
            generated=(root/"rm75_pro_interface.py").read_text()
            self.assertLess(generated.index("configure_cpu_renderer()"),generated.index("import mujoco"))
            self.assertNotIn('"MUJOCO_GL":"egl"',generated)
            self.assertNotIn("MUJOCO_GL='egl'",(root/"rm75_pro_queue_core.py").read_text())
            queue=(root/"rm75_pro_queue.py").read_text()
            self.assertLess(queue.index("require_acceptance(root,require_final=True)"),queue.index("runpy.run_path"))
            self.assertEqual(read(root/"CONTROL_PROTOCOL.json")["mode"],mode)
            self.assertIn("record_control(output",generated)
            # The native policy/IK source is byte-identical except path relocation.
            old=ast.parse((PACKAGE/"original_runtime/source/libero_rm75_policy.py").read_text())
            new=ast.parse((root/"source/libero_rm75_policy.py").read_text())
            for method in ("ik","_ik_single","grav_comp"):
                find=lambda t:next(n for n in ast.walk(t) if isinstance(n,ast.FunctionDef) and n.name==method)
                self.assertEqual(ast.dump(find(old)),ast.dump(find(new)))
            # The action expressions (including direction signs and the old IK target) do not change.
            old=ast.parse((PACKAGE/"original_runtime/rm75_pro_interface.py").read_text());new=ast.parse(generated)
            def action_assignments(tree):
                run=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=="run_episode")
                return [ast.dump(n) for n in ast.walk(run) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ("q_goal","q_now","actual_dt","dt") for t in n.targets)]
            self.assertEqual(action_assignments(old),action_assignments(new))


if __name__=="__main__":unittest.main(verbosity=2)
