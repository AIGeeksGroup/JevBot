"""Synthetic regression tests only; creates no benchmark or model results."""
import ast,copy,importlib.util,json,os,tempfile,unittest
from pathlib import Path
from unittest.mock import patch
import prepare
from sup_common import *
from table import assemble
from run import command

HERE=Path(__file__).resolve().parent

def stage(dimensions,*,complete=True):
    tasks=[dict(family=FAMILIES[(t%40)//10]) for t in range(80)]
    rows=[dict(task_index=t,init_index=i,success=(t%10==0 and i==0),wall_seconds=10.) for t in range(80) for i in range(50)]
    return dict(dimensions=dimensions,tasks=tasks,rows=rows,complete_verified=complete)

class TableTests(unittest.TestCase):
    def test_all16_cells_have500_and_macro_matches_raw_counts(self):
        value=assemble(stage(['position','task']),stage(['object','semantic']))
        self.assertTrue(value['complete_verified']);self.assertEqual(value['completed_valid'],8000)
        self.assertEqual(len(value['cells']),16);self.assertTrue(all(x['valid_completed']==500 for x in value['cells']))
        self.assertAlmostEqual(value['Avg'],.002)
    def test_two_dimensions_cannot_supply_four_dimension_average(self):
        after=stage(['object','semantic'],complete=False);after['rows']=[]
        value=assemble(stage(['position','task']),after)
        self.assertEqual(value['completed_valid'],4000);self.assertIsNone(value['Avg'])
        self.assertEqual(sum(c['success_rate'] is None for c in value['cells']),8)
    def test499_not_given_a_complete_cell_score(self):
        after=stage(['object','semantic'],complete=False);after['rows'].pop()
        value=assemble(stage(['position','task']),after)
        self.assertFalse(value['complete_verified']);self.assertIsNone(value['Avg'])
        self.assertEqual(sum(c['success_rate'] is None for c in value['cells']),1)
    def test_duplicate_key_refused(self):
        after=stage(['object','semantic']);after['rows'].append(after['rows'][0])
        with self.assertRaises(ValueError):assemble(stage(['position','task']),after)
    def test_raw_rates_not_rounded_before_average(self):
        before=stage(['position','task']);after=stage(['object','semantic'])
        for item in before['rows']+after['rows']:item['success']=False
        before['rows'][0]['success']=True
        value=assemble(before,after);self.assertEqual(value['Avg'],1/8000)
    def test_complete_zero_is_distinct_from_missing(self):
        before=stage(['position','task']);after=stage(['object','semantic'])
        for item in before['rows']+after['rows']:item['success']=False
        value=assemble(before,after);self.assertEqual(value['Avg'],0.0)
        self.assertTrue(all(c['success_rate']==0.0 for c in value['cells']))
    def test_missing_completion_proof_cannot_make_final_average(self):
        value=assemble(stage(['position','task']),stage(['object','semantic'],complete=False))
        self.assertIsNone(value['Avg']);self.assertFalse(value['complete_verified'])

class ScopeTests(unittest.TestCase):
    def test_real_assets80_conditions4000_unique_initial_states(self):
        value=prepare.verify_assets();self.assertEqual(value['conditions'],80)
        self.assertEqual({x['perturbation'] for x in value['tasks']},{'object','lan'})
    def test_raw_blobs_still_match_upstream_fixed_commit(self):
        import hashlib
        value=read(HERE/'ASSETS.json')
        for task in value['tasks']:
            for key in ('bddl','init_original'):
                body=(HERE/task[key]).read_bytes();meta=task[key+'_source']
                self.assertEqual(len(body),meta['size'])
                self.assertEqual(hashlib.sha1(b'blob '+str(len(body)).encode()+b'\0'+body).hexdigest(),meta['oid'])
    def test_inputs_names_map_the_four_task_families(self):
        tasks=read(HERE/'ASSETS.json')['tasks']
        for d in (0,40):
            for k,f in enumerate(FAMILIES):self.assertEqual(sum(t['family']==f for t in tasks[d:d+40]),10)
    def test_guard_rejects_diagnostic_and_nan_rows(self):
        good=dict(task_index=0,init_index=0,metric_eligible=True,success=False,status='VALID_EPISODE',not_formal_metrics=False,mujoco_warnings={},wall_seconds=1.)
        for change in [dict(not_formal_metrics=True),dict(metric_eligible=False),dict(wall_seconds=float('nan')),dict(mujoco_warnings={'BADQPOS':1}),dict(init_index=50),dict(task_index=80),dict(success=0)]:
            with self.assertRaises(ValueError):check_row({**good,**change},2)
    def test_no_policy_delta_in_worker_other_than_dimension_label(self):
        before='def f(task_index):\n    result.update(family=task["family"], dimension="position" if task_index < 40 else "task")\n    sim.step(25)\n'
        after=prepare.patch_worker(before)
        self.assertIn('sim.step(25)',after)
        self.assertEqual(after.replace('dimension="object" if task_index < 40 else "semantic"','dimension="position" if task_index < 40 else "task"'),before)
    def test_unknown_worker_layout_fails_closed(self):
        with self.assertRaises(RuntimeError):prepare.patch_worker('print("unreviewed worker")')
    def test_orchestration_phase_and_completion_names_change(self):
        text="phase='phase1_position_task'; dims=['position','task']; marker='COMPLETE_TWO_PERTURBATIONS.json'"
        after=prepare.scope_script(text)
        self.assertIn('phase2_object_semantic',after);self.assertIn("['object','semantic']",after);self.assertIn('COMPLETE_OBJECT_SEMANTIC.json',after)
    def test_no_implicit_paid_budget(self):
        with self.assertRaises(ValueError):command(Path('/unused'),2)
        with self.assertRaises(ValueError):command(Path('/unused'),2,max_spend_usd=float('inf'))
        self.assertIn('formal',command(Path('/unused'),2,max_spend_usd=1.))
    def test_resume_and_wall_switches_forwarded(self):
        argv=command(Path('/unused'),3,resume=True,wall_budget_hours=1)
        self.assertIn('--resume',argv);self.assertIn('--wall-budget-hours',argv)
    def test_prepare_never_overwrites_existing_root(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)
            with self.assertRaises(RuntimeError):prepare.create(path/'previous',path,1)
    def test_paths_cannot_escape_owned_runtime(self):
        with self.assertRaises(ValueError):inside(Path('/tmp/owned'),'../../outside')
    def test_legacy_latency_clock_is_rejected_before_supplement_preparation(self):
        with tempfile.TemporaryDirectory() as d:
            old=Path(d)/'previous';old.mkdir();write(old/'CONTROL_PROTOCOL.json',{'mode':'latency-v6'})
            with patch.object(prepare,'verify_stage',return_value={}):
                with self.assertRaises(RuntimeError):prepare.create(old,Path(d)/'new',1)

class EvidenceTests(unittest.TestCase):
    def fixture(self,root,baseline):
        import numpy as np,hashlib
        root.mkdir();bddl=root/'fixture.bddl';bddl.write_text('SYNTHETIC TEST INPUT, NEVER EVALUATED')
        states=np.arange(100.,dtype=np.float64).reshape(50,2);np.save(root/'fixture.npy',states,allow_pickle=False)
        tasks=[dict(family=FAMILIES[(t%40)//10],perturbation='swap' if t<40 else 'task',suite=FAMILIES[(t%40)//10]+('_swap' if t<40 else '_task'),name=str(t),bddl=str(bddl),bddl_sha256=sha(bddl),init_npy=str(root/'fixture.npy'),init_npy_sha256=sha(root/'fixture.npy')) for t in range(80)]
        write(root/'tasks.json',tasks);write(root/freeze_name(baseline),{'tasks.json':sha(root/'tasks.json')} if baseline==1 else {'hashes':{'tasks.json':sha(root/'tasks.json')}})
        source=sha(root/freeze_name(baseline));row=dict(task_index=0,init_index=0,success=False,metric_eligible=True,wall_seconds=1.,mujoco_warnings={})
        ledger=rows_at(root,baseline)
        if baseline==1:
            folder=ledger.parent/'00_libero_spatial_swap/init_00_attempt_1'
            row.update(suite=tasks[0]['suite'],task='0',attempt=1,output=str(folder),exit_code=0)
            raw=dict(success=False,failure_category='invalid_policy_action',worker_threads=1,mujoco_warnings={},metadata=dict(initial_index=0,initial_state_sha256=hashlib.sha256(states[0].tobytes()).hexdigest(),integrator_id=3,physics_timestep_seconds=.002))
        else:
            row.update(status='VALID_EPISODE',not_formal_metrics=False,source_manifest_sha256=source)
            folder=root/'formal'/('task_000_init_00' if baseline==2 else 'task_000/init_00')
            raw=dict(row)
            if baseline==3:row['output']=str(folder)
        write(folder/'result.json',raw)
        if baseline==3:
            path=folder/'audit/AUDIT_PASS.json';write(path,dict(status='PASS',source_manifest_sha256=source,audited_files_sha256={'result.json':sha(folder/'result.json')}))
            row['independent_audit']=dict(path=str(path),sha256=sha(path),result_sha256=sha(folder/'result.json'))
        ledger.parent.mkdir(parents=True,exist_ok=True);ledger.write_text(json.dumps(row)+'\n')
        return row,folder,ledger
    def test_closed_result_schemas_of_all_four_baselines(self):
        with tempfile.TemporaryDirectory() as d:
            for baseline in (1,2,3,4):
                root=Path(d)/str(baseline);self.fixture(root,baseline)
                value=verify_stage(root,baseline,require_complete=False)
                self.assertEqual(len(value['rows']),1);self.assertFalse(value['complete_verified'])
    def test_partial_previous_stage_cannot_admit_supplement(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'first';self.fixture(root,2)
            with self.assertRaises(ValueError):verify_stage(root,2,require_complete=True)
    def test_b1_wrong_initial_state_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'first';row,folder,ledger=self.fixture(root,1);raw=read(folder/'result.json');raw['metadata']['initial_index']=1;write(folder/'result.json',raw)
            with self.assertRaises(ValueError):verify_stage(root,1,require_complete=False)
    def test_changed_result_score_cannot_enter_table(self):
        with tempfile.TemporaryDirectory() as d:
            for baseline in (1,2,3,4):
                root=Path(d)/str(baseline);row,folder,ledger=self.fixture(root,baseline);raw=read(folder/'result.json');raw['success']=True;write(folder/'result.json',raw)
                with self.assertRaises(ValueError):verify_stage(root,baseline,require_complete=False)
    def test_unresolved_fault_blocks_continuation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'first';self.fixture(root,2);write(root/'STOPPED_FOR_INFRASTRUCTURE.json',{'test':True})
            with self.assertRaises(ValueError):verify_stage(root,2,require_complete=False)

if __name__=='__main__':unittest.main()
