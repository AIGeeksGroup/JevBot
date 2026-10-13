"""Packaging/migration acceptance on the local host; no robot, GPU, or paid API."""
import ast
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import unittest
for variable in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS','MAX_JOBS','LP_NUM_THREADS','NUMBA_NUM_THREADS'):
    os.environ[variable]='1'
import numpy as np

BASE=Path(__file__).resolve().parents[1]
CHECKS=Path(os.environ.get('RM75_TEST_ROOT',BASE/'.test_scratch')).resolve()/str(time.time_ns());CHECKS.mkdir(parents=True)
ROOTS={}
for baseline in (1,2):
    root=CHECKS/f'b{baseline}'
    package=BASE/f'baseline{baseline}_amd_handoff'
    subprocess.run([sys.executable,'-X','utf8',str(package/'tools/prepare_run.py'),'--baseline',str(baseline),'--run-root',str(root)],check=True)
    ROOTS[baseline]=root

def extract(path,name,namespace):
    tree=ast.parse(path.read_text(encoding='utf-8'))
    module=ast.Module(body=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name],type_ignores=[])
    exec(compile(module,str(path),'exec'),namespace)
    return namespace[name]

def long_path_digest(path):
    path=Path(path).resolve()
    if os.name=='nt':path=Path('\\\\?\\'+str(path))
    return hashlib.sha256(path.read_bytes()).hexdigest()

class MigrationTests(unittest.TestCase):
    def test_e4m3fn_software_decoder_all_256_bytes_on_cpu(self):
        import torch
        torch.set_num_threads(1)
        path=BASE/'baseline1_amd_handoff/tools/fp4_scale_decode.py'
        spec=importlib.util.spec_from_file_location('scale_decode_test',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        raw=torch.arange(256,dtype=torch.int32).to(torch.uint8);scales=raw.view(torch.float8_e4m3fn)
        actual=module.decode_e4m3fn(scales);expected=scales.float()
        self.assertTrue(torch.allclose(actual,expected,atol=0,rtol=0,equal_nan=True))
        zeros=expected==0
        self.assertTrue(torch.equal(torch.signbit(actual[zeros]),torch.signbit(expected[zeros])))
    def test_all_80_inputs_have_50_unique_original_states_and_hashes(self):
        for baseline,root in ROOTS.items():
            tasks=json.loads((root/'tasks.json').read_text())
            self.assertEqual(len(tasks),80)
            for task in tasks:
                for key,hashkey in (('bddl','bddl_sha256'),('init_npy','init_npy_sha256'),('init_original','init_sha256')):
                    self.assertEqual(hashlib.sha256(Path(task[key]).read_bytes()).hexdigest(),task[hashkey])
                states=np.load(task['init_npy'],allow_pickle=False)
                self.assertEqual(len(states),50)
                self.assertEqual(len({s.tobytes() for s in states}),50)
                self.assertTrue(np.isfinite(states).all())

    def test_all_generated_python_compiles_and_old_assets_paths_removed(self):
        for root in ROOTS.values():
            for file in list(root.glob('*.py'))+list((root/'source').glob('*.py')):
                text=file.read_text(encoding='utf-8');ast.parse(text)
                for path in ('/root/autodl-tmp/rm75work','/root/autodl-tmp/rm_models','/root/autodl-tmp/baseline1_extra3_20261011','/root/autodl-tmp/baseline2_prepare_20261012'):
                    self.assertNotIn(path,text,str(file))

    def test_no_actuation_or_physics_change_in_baseline1(self):
        root=ROOTS[1];original=BASE/'baseline1_amd_handoff/original_runtime'
        old=ast.parse((original/'rm75_pro_interface.py').read_text(encoding='utf-8'))
        new=ast.parse((root/'rm75_pro_interface.py').read_text(encoding='utf-8'))
        def function(tree,name):return next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name==name)
        self.assertEqual(ast.dump(function(old,'guarded_physics_step')),ast.dump(function(new,'guarded_physics_step')))
        class WithoutVideo(ast.NodeTransformer):
            def visit_If(self,node):
                if any(isinstance(n,ast.Name) and n.id in ('renderer','record_video') for n in ast.walk(node.test)):
                    return None
                return self.generic_visit(node)
        def frame(tree):return next(n for n in ast.walk(function(tree,'run_episode')) if isinstance(n,ast.For) and isinstance(n.target,ast.Name) and n.target.id=='frame')
        self.assertEqual(ast.dump(WithoutVideo().visit(frame(old))),ast.dump(WithoutVideo().visit(frame(new))))
        def assignments(tree):
            body=function(tree,'run_episode')
            return [ast.dump(n) for n in ast.walk(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in ('actual_dt','dt','n','q_goal','q_now') for t in n.targets)]
        self.assertEqual(assignments(old),assignments(new))
        old_policy=ast.parse((original/'source/libero_rm75_policy.py').read_text())
        new_policy=ast.parse((root/'source/libero_rm75_policy.py').read_text())
        method=lambda tree:next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='ik')
        self.assertEqual(ast.dump(method(old_policy)),ast.dump(method(new_policy)))

    def test_generated_source_freeze_detects_drift(self):
        for baseline,root in ROOTS.items():
            class Fault(RuntimeError):pass
            namespace={'Path':Path,'json':json,'hashlib':hashlib,'InterfaceFault':Fault,'digest':long_path_digest}
            func=extract(root/('baseline1_v3_integrity.py' if baseline==1 else 'worker.py'),'verify_sources',namespace)
            func(root)
            victim=root/('baseline1_exact_query_cache.py' if baseline==1 else 'protocol.py');saved=victim.read_bytes()
            try:
                victim.write_bytes(saved+b'\n# deliberate local regression\n')
                with self.assertRaises(RuntimeError):func(root)
            finally:victim.write_bytes(saved)
            func(root)

    def test_model_inventory_is_not_old_process_or_old_acceptance(self):
        b1=ROOTS[1];manifest=json.loads((b1/'manifest.json').read_text())
        self.assertIsNone(manifest['model_service_pid']);self.assertIsNone(manifest['model_checkpoint'])
        for name in ('cache_service_proof.json','AMD_ACCEPTANCE_PASS.json','model_server_snapshot.json','INTERFACE_VALIDATED.json','INDEPENDENT_AUDIT_PASS.json'):
            self.assertFalse((b1/name).exists())
        self.assertEqual(json.loads((b1/'MIGRATION_PROVENANCE.json').read_text())['imported_previous_formal_scores'],0)

    def test_paid_budget_prevents_http_before_request_is_counted(self):
        path=ROOTS[2]/'cloud_client.py';spec=importlib.util.spec_from_file_location('migrated_cloud_client',path);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        client=module.TypeSafeClient('jev-1.13.0',5,key='local-test-placeholder')
        client._send=lambda data: (_ for _ in ()).throw(AssertionError('Budget guard sent HTTP'))
        old=os.environ.get('BASELINE2_EPISODE_SPEND_LIMIT_USD');os.environ['BASELINE2_EPISODE_SPEND_LIMIT_USD']='0.001'
        try:
            with self.assertRaisesRegex(module.CloudFault,'spending limit'):client.decide({}, {'q':{'type':'choice','instructions':'choose','criteria':{'a':'a','b':'b'}}})
            self.assertEqual(client.requests,0)
        finally:
            if old is None:os.environ.pop('BASELINE2_EPISODE_SPEND_LIMIT_USD',None)
            else:os.environ['BASELINE2_EPISODE_SPEND_LIMIT_USD']=old

    def test_generated_cloud_hooks_reserve_before_counter_and_account_fault_receipt(self):
        root=ROOTS[2];sys.path.insert(0,str(root))
        import cost_accounting as money
        from handoff_common import write,read
        path=root/'cloud_client.py';spec=importlib.util.spec_from_file_location('cloud_hook_test',path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        questions={'q':{'type':'choice','instructions':'choose','criteria':{'a':'a','b':'b'}}}
        old=dict(os.environ);os.environ.update(BASELINE2_ROOT=str(root),BASELINE2_EPISODE_SPEND_LIMIT_USD='.2')
        try:
            client=module.TypeSafeClient('jev-1.13.0',5,key='offline-placeholder',log_path=root/'pilot/local_fixture/requests.jsonl')
            client._send=lambda data: (_ for _ in ()).throw(AssertionError('Unfunded test sent HTTP'))
            with self.assertRaises(money.BudgetFault):client.decide({},questions)
            self.assertEqual(client.requests,0)
            write(root/'BUDGET_POLICY.json',{'model':'jev-1.13.0','verified_opening_balance_usd':50,'allocation_usd':45,
                'safety_reserve_usd':5,'exclusive_allocation_confirmed':True,'input_price_usd_per_million':.042,
                'max_projected_days':20,'pilot_ceiling_usd':.2,'verified_at_beijing':'offline fixture'})
            data={'model':'jev-1.13.0','usage':{'input_tokens':1000,'output_tokens':12},'answers':{
                'q':{'type':'choice','choice':'a','confidence':.8,'probabilities':{'a':.8,'b':.2}}}}
            client._send=lambda encoded:data
            client.decide({},questions)
            self.assertEqual(money.budget_status(root)['requests'],1)
            self.assertAlmostEqual(money.budget_status(root)['known_spend_usd'],.000042)
            data['answers']['q']['choice']='unknown option'
            with self.assertRaises(module.CloudFault):client.decide({},questions)
            self.assertEqual(money.budget_status(root)['requests'],2)
            self.assertAlmostEqual(money.budget_status(root)['known_spend_usd'],.000084)
            self.assertEqual(read(root/'ACTIVE_API_REQUEST.json')['status'],'RECEIPT_SAVED')
        finally:
            os.environ.clear();os.environ.update(old);sys.path.remove(str(root))

    def test_formal_inventory_has_exact_4000_unique_cases(self):
        tasks=json.loads((ROOTS[2]/'tasks.json').read_text())
        cases=[(base+family*10+offset,init) for init in range(50) for offset in range(10) for family in range(4) for base in (0,40)]
        self.assertEqual(len(cases),4000);self.assertEqual(set(cases),{(t,i) for t in range(80) for i in range(50)})
        families={tasks[t]['family'] for t,i in cases};self.assertEqual(len(families),4)

    def test_baseline2_bootstrap_does_not_shadow_standard_library_queue(self):
        root=ROOTS[2]
        self.assertFalse((root/'queue.py').exists())
        self.assertTrue((root/'baseline2_offline_queue.py').exists())
        program="import queue, concurrent.futures; assert hasattr(queue,'SimpleQueue'); executor=concurrent.futures.ThreadPoolExecutor(1); executor.shutdown(); print('PASS')"
        checked=subprocess.run([sys.executable,'-X','utf8','-c',program],cwd=root,capture_output=True,text=True,encoding='utf-8')
        self.assertEqual(checked.returncode,0,checked.stdout+checked.stderr)
        self.assertIn('PASS',checked.stdout)

    def test_retired_launcher_cannot_start_paid_pilot(self):
        root=ROOTS[2]
        blocked=subprocess.run([sys.executable,'-X','utf8',str(root/'baseline2_offline_queue.py'),
            '--root',str(root),'--mode','pilot'],cwd=root,capture_output=True,text=True,encoding='utf-8')
        self.assertNotEqual(blocked.returncode,0)
        self.assertIn('invalid choice',blocked.stderr)
        self.assertFalse((root/'PILOT_ATTEMPTS.jsonl').exists())
        recovery=subprocess.run([sys.executable,'-X','utf8',str(root/'validate_before_resume.py')],cwd=root,capture_output=True,text=True,encoding='utf-8')
        self.assertNotEqual(recovery.returncode,0)
        self.assertIn('retired',recovery.stderr)

    def test_partial_episode_excluded_and_pilot_budget_gate_stops(self):
        tools=BASE/'baseline2_amd_handoff/tools';spec=importlib.util.spec_from_file_location('handoff_helpers_test',tools/'handoff_common.py');helper=importlib.util.module_from_spec(spec);spec.loader.exec_module(helper)
        func=extract(tools/'b2_campaign.py','summarize',{'completed_cost':helper.completed_cost})
        rows=[{'status':'VALID_EPISODE','metric_eligible':True,'success':False,'wall_seconds':300,'api':{'estimated_cost_usd':.02}},
              {'status':'INFRASTRUCTURE_FAULT','metric_eligible':False,'success':False,'wall_seconds':20,'api':{'estimated_cost_usd':.003}}]
        summary=func(rows,4000)
        self.assertEqual(summary['valid_completed'],1);self.assertEqual(summary['mean_complete_wall_seconds'],300)
        self.assertAlmostEqual(summary['known_spend_usd'],.023)
        with self.assertRaisesRegex(RuntimeError,'exceeds'):helper.require_budget(50,.022932798*4000*1.25)

suite=unittest.defaultTestLoader.loadTestsFromTestCase(MigrationTests)
result=unittest.TextTestRunner(verbosity=2).run(suite)
checks=[]
for baseline,test in ((1,'test_v6_runtime_fixes'),(2,'test_protocol')):
    proc=subprocess.run([sys.executable,'-X','utf8','-m','unittest','-v',test],cwd=ROOTS[baseline],capture_output=True,text=True,encoding='utf-8')
    (CHECKS/f'baseline{baseline}_original_unit_tests.txt').write_text(proc.stdout+proc.stderr,encoding='utf-8')
    checks.append({'baseline':baseline,'unit_suite':test,'exit_code':proc.returncode})
    if proc.returncode:print(proc.stdout+proc.stderr)
report={'local_migration_acceptance':'PASS' if result.wasSuccessful() and all(c['exit_code']==0 for c in checks) else 'FAIL',
        'migration_tests':result.testsRun,'failures':len(result.failures),'errors':len(result.errors),'original_unit_suites':checks,
        'generated_roots':{str(k):str(v) for k,v in ROOTS.items()},'no_gpu_execution':True,'no_mujoco_simulation':True,'no_paid_api_calls':True}
(CHECKS/'LOCAL_MIGRATION_VALIDATION.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))
raise SystemExit(0 if report['local_migration_acceptance']=='PASS' else 1)
