"""Guards/aggregation tests; synthetic rows are never production receipts."""
import copy,json,tempfile,unittest,contextlib,os
from pathlib import Path
from unittest.mock import patch
from report import build,FAMILIES,CAPS
from common import read,write,sha
import formal
SOURCE='a'*64
def sample(t=0,i=0):
    family=FAMILIES[(t%40)//10]
    return dict(task_index=t,init_index=i,status='VALID_EPISODE',metric_eligible=True,not_formal_metrics=False,family=family,dimension='position' if t<40 else 'task',max_control_steps=CAPS[family],success=False,termination='environment_action_limit',control=dict(control_steps=CAPS[family]),mujoco_warnings={},wall_seconds=100.,queue_wall_seconds=130.,audit_wall_seconds=29.,source_manifest_sha256=SOURCE,independent_audit=dict(status='PASS',source_manifest_sha256=SOURCE),model=dict(native_http_requests=100,logical_requests=50,input_tokens=10000))
class Checks(unittest.TestCase):
    def test_all4000_unique_failures_are_complete_and_zero_is_valid(self):
        r=build([sample(t,i) for i in range(50) for t in range(80)])
        self.assertTrue(r['complete_verified']);self.assertEqual(r['main_table_success_rate'],0.)
        self.assertTrue(all(g['completed']==500 for g in r['groups']))
    def test_partial_cannot_enter_main_table(self):
        r=build([sample()]);self.assertIsNone(r['main_table_success_rate']);self.assertFalse(r['complete_verified'])
    def test_eta_includes_actual_audit_time(self):
        r=build([sample()]);self.assertAlmostEqual(r['remaining_days_estimate'],3999*130/86400)
    def test_diagnostic_rejected(self):
        r=sample();r['not_formal_metrics']=True
        with self.assertRaises(ValueError):build([r])
    def test_duplicate_valid_failure_rejected(self):
        with self.assertRaises(ValueError):build([sample(),sample()])
    def test_fault_rejected_instead_of_counted_as_failure(self):
        r=sample();r.update(status='INFRASTRUCTURE_FAULT',metric_eligible=False)
        with self.assertRaises(ValueError):build([r])
    def test_scope_and_metadata(self):
        for key,value in [('task_index',80),('init_index',50),('dimension','object'),('family','libero_10'),('max_control_steps',100)]:
            r=sample();r[key]=value
            with self.assertRaises(ValueError):build([r])
    def test_numerical_warning_rejected(self):
        r=sample();r['mujoco_warnings']={'BADQPOS':1}
        with self.assertRaises(ValueError):build([r])
    def test_nonfinite_time_rejected(self):
        for value in [float('nan'),float('inf'),-1]:
            r=sample();r['wall_seconds']=value
            with self.assertRaises(ValueError):build([r])
    def test_success_requires_official_success_reason(self):
        r=sample();r['success']=True
        with self.assertRaises(ValueError):build([r])
    def test_policy_budget_failure_is_valid_complete_failure(self):
        r=sample();r.update(termination='visual_policy_failure');r['control']['control_steps']=20
        self.assertEqual(build([r])['completed_valid'],1)
    def test_missing_independent_audit_rejected(self):
        r=sample();r.pop('independent_audit')
        with self.assertRaises(ValueError):build([r])
    def test_source_versions_cannot_mix(self):
        a,b=sample(),sample(1);b['source_manifest_sha256']='b'*64;b['independent_audit']['source_manifest_sha256']='b'*64
        with self.assertRaises(ValueError):build([a,b])
    def test_audit_source_binding(self):
        r=sample();r['independent_audit']['source_manifest_sha256']='b'*64
        with self.assertRaises(ValueError):build([r])
    def acceptance(self,root):
        for name in ['PRECHECKS_PASS.json','PILOT_ACCEPTED.json','INDEPENDENT_AUDIT_PASS.json','NATIVE_SMOKE_PASS.json']:
            write(root/name,dict(status='PASS',source_manifest_sha256=SOURCE,valid_episodes=3,real_scene_conditions=80,initial_states_checked=4000))
    def test_formal_cannot_start_without_three_current_target_receipts(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with patch.object(formal,'verify_runtime',return_value=SOURCE),patch.object(formal,'health') as health:
                with self.assertRaises(FileNotFoundError):formal.admit(root)
                health.assert_not_called()
    def test_historical_nvidia_receipt_does_not_admit_new_amd_freeze(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.acceptance(root);v=read(root/'PILOT_ACCEPTED.json');v['source_manifest_sha256']='b'*64;write(root/'PILOT_ACCEPTED.json',v)
            with patch.object(formal,'verify_runtime',return_value=SOURCE),patch.object(formal,'health') as health:
                with self.assertRaises(RuntimeError):formal.admit(root)
                health.assert_not_called()
    def test_fault_marker_blocks_resume(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.acceptance(root);write(root/'FORMAL_STOPPED_FAULT.json',dict(error='known fault'))
            with patch.object(formal,'verify_runtime',return_value=SOURCE):
                with self.assertRaisesRegex(RuntimeError,'Unresolved'):formal.admit(root)
    def test_storage_guard_precedes_model_or_dispatch(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.acceptance(root)
            with patch.object(formal,'verify_runtime',return_value=SOURCE),patch.object(formal,'storage_projection',return_value=10**30),patch.object(formal,'health') as health:
                with self.assertRaisesRegex(RuntimeError,'storage'):formal.admit(root)
                health.assert_not_called()
    def test_unlogged_attempt_not_overwritten(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.acceptance(root);(root/'formal/task_000/init_00').mkdir(parents=True)
            with patch.object(formal,'verify_runtime',return_value=SOURCE):
                with self.assertRaisesRegex(RuntimeError,'Unlogged'):formal.admit(root)
    def test_current_accepted_zero_success_pilot_can_admit(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);self.acceptance(root)
            with patch.object(formal,'verify_runtime',return_value=SOURCE),patch.object(formal,'storage_projection',return_value=1),patch.object(formal,'health') as health:
                self.assertEqual(formal.admit(root)['source_manifest_sha256'],SOURCE);health.assert_called_once()
    def test_tampered_result_artifact_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'formal/task_000/init_00';out.mkdir(parents=True);write(out/'result.json',dict(success=False))
            proof=out/'AUDIT_PASS.json';write(proof,dict(status='PASS'))
            row=sample();row.update(output=str(out),independent_audit=dict(path=str(proof),sha256=sha(proof),result_sha256='0'*64))
            with self.assertRaisesRegex(RuntimeError,'evidence'):formal.verify_row_artifacts(root,row)
    def test_fake_model_transport_is_unavailable(self):
        from local_client import LocalClient
        with self.assertRaises(ValueError):LocalClient(Path('/unused'),5,transport=lambda x:x)
    def test_no_card_resource_guard_precedes_simulation_imports(self):
        import resource_gate
        with patch.object(resource_gate,'available_ram',return_value=2*2**30):
            with self.assertRaisesRegex(RuntimeError,'3 GiB'):resource_gate.simulation_gate()
    def test_unresolved_fault_suppresses_complete_table_score(self):
        from report import export
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);write(root/'source_manifest.json',{});write(root/'FORMAL_STOPPED_FAULT.json',dict(error='pending'))
            r=export(root,[sample(t,i) for i in range(50) for t in range(80)],'STOPPED')
            self.assertFalse(r['complete_verified']);self.assertIsNone(r['main_table_success_rate'])
    def test_recovery_requires_explicit_reason_and_confirmation(self):
        import recovery
        with tempfile.TemporaryDirectory() as folder:
            with patch.object(recovery,'verify_runtime',return_value=SOURCE):
                with self.assertRaisesRegex(RuntimeError,'requires'):recovery.recover(Path(folder),'quarantine-incomplete')
    def test_recovery_cannot_quarantine_valid_model_failure(self):
        import recovery
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'formal/task_000/init_00';out.mkdir(parents=True);write(out/'result.json',sample())
            with patch.object(recovery,'verify_runtime',return_value=SOURCE),patch.object(recovery,'campaign_lock',return_value=contextlib.nullcontext()),patch.object(recovery,'inactive'):
                with self.assertRaisesRegex(RuntimeError,'must be adopted'):recovery.recover(root,'quarantine-incomplete','diagnosed',True)
            self.assertTrue((out/'result.json').exists());self.assertFalse((root/'FORMAL_RESULTS.jsonl').exists())
    def test_quarantine_preserves_incomplete_attempt_and_fault_history(self):
        import recovery
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);write(root/'source_manifest.json',{});write(root/'FORMAL_STOPPED_FAULT.json',dict(error='lost connection'))
            out=root/'formal/task_000/init_00';out.mkdir(parents=True);write(out/'result.json',dict(status='INFRASTRUCTURE_FAULT',metric_eligible=False))
            (out/'raw.txt').write_text('partial evidence')
            with patch.object(recovery,'verify_runtime',return_value=SOURCE),patch.object(recovery,'campaign_lock',return_value=contextlib.nullcontext()),patch.object(recovery,'inactive'):
                recovery.recover(root,'quarantine-incomplete','confirmed external interruption',True)
            self.assertEqual(len(list((root/'quarantine').rglob('raw.txt'))),1)
            self.assertFalse((root/'FORMAL_STOPPED_FAULT.json').exists());self.assertTrue(list((root/'fault_history').glob('RESOLVED_*.json')))
    def test_failed_recovery_audit_keeps_valid_closed_result(self):
        import recovery
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);out=root/'formal/task_000/init_00';out.mkdir(parents=True);write(out/'result.json',sample())
            with patch.object(recovery,'verify_runtime',return_value=SOURCE),patch.object(recovery,'campaign_lock',return_value=contextlib.nullcontext()),patch.object(recovery,'inactive'),patch.object(recovery,'run_owned',return_value=1):
                with self.assertRaisesRegex(RuntimeError,'did not audit'):recovery.recover(root,'adopt-completed','confirmed queue interruption',True)
            self.assertTrue((out/'result.json').exists());self.assertFalse((root/'FORMAL_RESULTS.jsonl').exists())
    @unittest.skipIf(os.name=='nt','Linux process/locking contract')
    def test_another_campaign_lock_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)
            with formal.campaign_lock(root):
                with self.assertRaisesRegex(RuntimeError,'Another'):
                    with formal.campaign_lock(root):pass
if __name__=='__main__':unittest.main(verbosity=2)
