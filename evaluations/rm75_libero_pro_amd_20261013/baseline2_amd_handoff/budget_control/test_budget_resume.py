"""Offline regression tests. No network, model, GPU, simulation or paid API."""
import base64
from contextlib import redirect_stdout
import importlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import manage as m
from worker_entry import receipt_client

class FundingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        supplied=os.environ.get('BASELINE2_TEST_ORIGINAL_TOOLS')
        cls.tools=Path(supplied).resolve() if supplied else m.HERE.parent/'tools'
        if not (cls.tools/'cost_accounting.py').exists():raise RuntimeError('Original frozen baseline2 tools required for offline arithmetic tests')
        sys.path.insert(0,str(cls.tools))
        cls.cost=importlib.import_module('cost_accounting')
        cls.common=importlib.import_module('handoff_common')

    def setUp(self):
        base=Path(os.environ.get('BASELINE2_TEST_TMP_ROOT',Path.cwd()/'.budget_resume_test_tmp')).resolve()
        base.mkdir(parents=True,exist_ok=True)
        self.temp=tempfile.TemporaryDirectory(dir=base);self.root=Path(self.temp.name)
        self.root.resolve().relative_to(base)
        for name in ('cost_accounting.py','handoff_common.py'):
            shutil.copy2(self.tools/name,self.root/name)
        m.write(self.root/'MIGRATION_PROVENANCE.json',{'package':str(self.tools.parent)})
        m.write(self.root/'migration_tool_hashes.json',{})
        official=self.root/'official';official.mkdir()
        (official/'EXPORTED_REVISION.txt').write_text('fixture-revision')
        m.write(official/'CODE_HASHES.json',{})
        m.write(self.root/'reference.json',{'official_code_root':str(official),
            'official_code_hashes_sha256':m.sha(official/'CODE_HASHES.json'),'official_code_revision':'fixture-revision'})
        m.write(self.root/'source_manifest.json',{'hashes':{name:m.sha(self.root/name) for name in ('cost_accounting.py','handoff_common.py')}})
        self.source=m.sha(self.root/'source_manifest.json')
        m.write(self.root/'BUDGET_POLICY.json',{'model':'jev-1.13.0','exclusive_allocation_confirmed':True,
             'verified_opening_balance_usd':10,'safety_reserve_usd':1,'allocation_usd':.2,'pilot_ceiling_usd':.2,
             'max_projected_days':30,'input_price_usd_per_million':.042,'verified_at_beijing':'fixture'})
        self.release=patch.object(m,'verify_release',return_value='unit-fixture-release');self.release.start()
        m.attach(self.root)
        self.env=patch.dict(os.environ,{'BASELINE2_ROOT':str(self.root),'BASELINE2_CAMPAIGN_MODE':'pilot',
                                      'BASELINE2_EPISODE_SPEND_LIMIT_USD':'.2'});self.env.start()

    def tearDown(self):self.env.stop();self.release.stop();self.temp.cleanup()

    def topup(self,**overrides):
        args=dict(balance='10',total_ceiling='.5',reserve='1',reviewer='unit-reviewer',evidence='offline fixture; not a real balance')
        args.update(overrides);return m.topup(self.root,**args)

    def client(self,output=None):
        output=output or self.root/'formal/task_000_init_00'
        output.mkdir(parents=True,exist_ok=True)
        return SimpleNamespace(transport=None,log_path=output/'requests.jsonl',requests=0,input_tokens=0,
                               output_tokens=0,model='jev-1.13.0')

    def receipt(self,client,tokens=100,denied=False):
        self.cost.before_request(client);client.requests+=1
        event={'request_index':client.requests,'http_status':402 if denied else 200,'status':'INFRASTRUCTURE_FAULT' if denied else 'PASS'}
        if denied:
            raw=json.dumps({'error':{'code':'insufficient_balance'}}).encode()
            event.update(raw_response_base64=base64.b64encode(raw).decode(),raw_response_sha256=__import__('hashlib').sha256(raw).hexdigest())
        else:
            client.input_tokens+=tokens
            event.update(response={'model':client.model,'usage':{'input_tokens':tokens,'output_tokens':0}})
        self.common.append(client.log_path,event)
        if denied:
            with self.assertRaises(self.cost.BudgetFault):self.cost.after_response(client,event)
        else:self.cost.after_response(client,event)
        return event

    def stopped_output(self,kind='DECLARED_ALLOCATION_EXHAUSTED'):
        output=self.root/'formal/task_000_init_00';output.mkdir(parents=True)
        result={'task_index':0,'init_index':0,'status':'INFRASTRUCTURE_FAULT','metric_eligible':False,
                'success':False,'error_type':'BudgetFault','mujoco_warnings':{},
                'started_utc':'2026-10-23T00:00:00+00:00','completed_utc':'2026-10-23T00:00:03+00:00'}
        m.write(output/'result.json',result)
        m.write(self.root/'BUDGET_LIMIT.json',{'status':'STOP_BEFORE_NEXT_REQUEST','beijing':'2026-10-23T00:00:02+00:00'})
        m.save_stop(self.root,'formal',kind,{'task_index':0,'init_index':0},output)
        return output

    def test_insufficient_message_is_exact_and_not_metric_failure(self):
        with redirect_stdout(io.StringIO()) as out:m.save_stop(self.root,'formal','DECLARED_ALLOCATION_EXHAUSTED')
        self.assertEqual(out.getvalue(),'额度不够\n');self.assertIs(m.read(self.root/m.STOP)['metric_eligible'],False)

    def test_before_request_blocks_without_http_or_unpriced_receipt(self):
        os.environ['BASELINE2_EPISODE_SPEND_LIMIT_USD']='0.00001'
        with self.assertRaises(self.cost.BudgetFault):self.cost.before_request(self.client())
        self.assertFalse((self.root/'ACTIVE_API_REQUEST.json').exists())
        self.assertEqual(self.cost.budget_status(self.root)['requests'],0)

    def test_topup_keeps_both_accounting_files_byte_exact(self):
        self.receipt(self.client())
        old={p:m.sha(self.root/p) for p in ('API_COST_STATE.json','api_cost_ledger.jsonl')}
        self.topup()
        self.assertEqual(old,{p:m.sha(self.root/p) for p in old})
        self.assertGreater(self.cost.budget_status(self.root)['known_spend_usd'],0)

    def test_current_balance_is_not_added_twice(self):
        self.receipt(self.client(),tokens=1000)
        spent=self.cost.budget_status(self.root)['known_spend_usd'];self.topup(balance='3',reserve='1')
        status=self.cost.budget_status(self.root)
        self.assertAlmostEqual(status['expected_account_balance_usd'],3)
        self.assertAlmostEqual(status['remaining_allocation_usd'],.5-spent)

    def test_topup_preserves_source_freeze(self):
        self.topup();self.assertEqual(self.source,m.verify_runtime(self.root))

    def test_topup_rejects_unfunded_ceiling(self):
        with self.assertRaises(ValueError):self.topup(balance='1.01',reserve='1')

    def test_topup_rejects_negative_nonfinite_and_lowered_ceiling(self):
        for value in ('-1','NaN','Infinity','.1'):
            with self.subTest(value=value),self.assertRaises((ValueError,ArithmeticError)):
                self.topup(total_ceiling=value)

    def test_unpriced_receipt_cannot_be_bypassed_by_topup(self):
        self.receipt(self.client(),denied=True)
        with self.assertRaisesRegex(RuntimeError,'Unpriced'):self.topup()

    def test_inflight_request_cannot_be_bypassed(self):
        self.cost.before_request(self.client())
        with self.assertRaisesRegex(RuntimeError,'in-flight'):self.topup()

    def test_no_generic_http_403_or_429_is_called_credit(self):
        for status in (403,429,500):self.assertFalse(m.provider_credit({'http_status':status}))
        raw=base64.b64encode(b'{"error":{"code":"rate_limit_exceeded"}}').decode()
        self.assertFalse(m.provider_credit({'http_status':429,'raw_response_base64':raw}))

    def test_explicit_credit_402_and_429_codes_are_recognized(self):
        self.assertTrue(m.provider_credit({'http_status':402}))
        raw=base64.b64encode(b'{"error":{"code":"insufficient_quota"}}').decode()
        self.assertTrue(m.provider_credit({'http_status':429,'raw_response_base64':raw}))

    def test_recover_requires_fresh_funding_record(self):
        self.stopped_output()
        with self.assertRaisesRegex(RuntimeError,'freshly'):m.recover_budget(self.root)

    def test_recovery_archives_partial_and_keeps_completed_ledger(self):
        output=self.stopped_output();history=self.root/'formal/episodes.jsonl';history.write_text('preserved completed rows\n')
        before=m.sha(history);self.topup();archive=m.recover_budget(self.root)
        self.assertFalse(output.exists());self.assertTrue((archive/'episode/result.json').exists())
        self.assertEqual(before,m.sha(history));self.assertFalse((self.root/m.STOP).exists())

    def test_valid_model_failure_is_never_retried(self):
        output=self.stopped_output();value=m.read(output/'result.json');value.update(status='VALID_EPISODE',metric_eligible=True)
        m.write(output/'result.json',value);self.topup()
        with self.assertRaisesRegex(RuntimeError,'Never replace'):m.recover_budget(self.root)

    def test_unrelated_fault_is_not_cleared_or_episode_moved(self):
        output=self.stopped_output();m.write(self.root/'STOPPED_FOR_INFRASTRUCTURE.json',{'output':str(self.root/'other')})
        self.topup()
        with self.assertRaisesRegex(RuntimeError,'Unrelated'):m.recover_budget(self.root)
        self.assertTrue(output.exists());self.assertTrue((self.root/'STOPPED_FOR_INFRASTRUCTURE.json').exists())

    def test_funding_renewal_does_not_create_technical_approval(self):
        self.topup();self.assertFalse((self.root/'FORMAL_READY.json').exists())

    def test_funding_only_renewal_preserves_technical_review(self):
        old={'status':'PASS','source_manifest_sha256':self.source,'budget_policy_sha256':m.sha(self.root/'BUDGET_POLICY.json'),
             'video_and_control_review_confirmed':True,'no_unresolved_code_bugs_confirmed':True,'reviewer':'original operator'}
        m.write(self.root/'FORMAL_READY.json',old);self.topup();new=m.read(self.root/'FORMAL_READY.json')
        self.assertEqual(new['reviewer'],old['reviewer']);self.assertEqual(new['source_manifest_sha256'],self.source)
        self.assertEqual(new['budget_policy_sha256'],m.sha(self.root/'BUDGET_POLICY.json'))

    def test_source_drift_blocks_funding(self):
        (self.root/'cost_accounting.py').write_text('# changed')
        with self.assertRaisesRegex(RuntimeError,'Frozen runtime'):self.topup()

    def test_ledger_checkpoint_mismatch_blocks_funding(self):
        self.receipt(self.client());self.common.append(self.root/'api_cost_ledger.jsonl',{'truncated_fixture':True})
        with self.assertRaises(self.cost.BudgetFault):self.topup()

    def test_receipt_hardlink_is_unique_without_payload_changes(self):
        class Base:
            def __init__(self,**kwargs):self.kwargs=kwargs
        folder=self.root/'test_stream';folder.mkdir();legacy=folder/'requests.jsonl'
        instance=receipt_client(Base)(log_path=legacy,transport=None,model='jev-1.13.0')
        actual=instance.kwargs['log_path'];actual.write_text('receipt bytes')
        self.assertEqual(legacy.read_bytes(),actual.read_bytes());self.assertNotEqual(legacy,actual)
        self.assertEqual(instance.kwargs['model'],'jev-1.13.0')

    def test_provider_denial_needs_exact_manual_price_evidence(self):
        output=self.stopped_output(kind='PROVIDER_INSUFFICIENT_CREDIT');client=self.client(output)
        event=self.receipt(client,denied=True)
        # The saved result hash is unchanged; raw denial is now available.
        request=m.lines(self.root/'api_cost_ledger.jsonl')[-1]
        proof={'model':'jev-1.13.0','request_key':request['request_key'],'raw_response_sha256':event['raw_response_sha256'],
               'provider_confirmed':False,'evidence_source':'offline supplier receipt fixture','input_tokens':0,'output_tokens':0,'charged_usd':'0'}
        file=self.root/'provider_evidence.json';m.write(file,proof)
        with self.assertRaisesRegex(RuntimeError,'Provider evidence'):m.reconcile(self.root,file,'unit reviewer')
        proof['provider_confirmed']=True;m.write(file,proof);m.reconcile(self.root,file,'unit reviewer')
        self.assertEqual(self.cost.budget_status(self.root)['unpriced_requests'],0)
        self.assertEqual(len(m.lines(self.root/'api_cost_ledger.jsonl')),2)
        self.assertEqual(m.lines(self.root/'api_cost_ledger.jsonl')[0]['price_verified'],False)

    def test_legacy_time_plan_fault_is_not_mislabelled(self):
        m.write(self.root/'BUDGET_LIMIT.json',{'status':'BUDGET_OR_TIME_STOP','reason':'Full-episode runtime forecast exceeds declared time plan'})
        with self.assertRaisesRegex(RuntimeError,'not proven'):m.adopt_legacy_stop(self.root,'formal')

    def test_legacy_funding_stop_can_be_adopted(self):
        m.write(self.root/'BUDGET_LIMIT.json',{'status':'BUDGET_OR_TIME_STOP',
                 'reason':'BudgetFault: Measured conservative forecast exceeds available allocation; formal dispatch blocked'})
        with redirect_stdout(io.StringIO()) as out:m.adopt_legacy_stop(self.root,'formal')
        self.assertIn('额度不够',out.getvalue())

    def test_staged_funding_transaction_can_finish_after_interruption(self):
        with patch.object(m,'finish_funding',side_effect=RuntimeError('fixture interruption')):
            with self.assertRaisesRegex(RuntimeError,'fixture interruption'):self.topup()
        self.assertTrue((self.root/'FUNDING_CHANGE_PENDING.json').exists())
        with self.assertRaisesRegex(RuntimeError,'Incomplete funding'):m.verify_binding(self.root)
        m.finish_funding(self.root)
        self.assertFalse((self.root/'FUNDING_CHANGE_PENDING.json').exists())
        self.assertEqual(self.cost.policy(self.root)['allocation_usd'],'0.5')

    def setup_driver(self):
        cases=[{'task_index':26,'init_index':14,'family':'libero_goal','dimension':'position'},
               {'task_index':0,'init_index':25,'family':'libero_spatial','dimension':'position'},
               {'task_index':43,'init_index':3,'family':'libero_spatial','dimension':'task'}]
        m.write(self.root/'PILOT_PREREGISTERED.json',{'cases':cases})
        for name in ('INTERFACE_VALIDATED.json','REQUEST_CHAIN_VALIDATED.json'):
            m.write(self.root/name,{'status':'PASS','source_manifest_sha256':self.source})
        (self.root/'baseline2_offline_queue.py').write_text('def b1_health(root): return {"healthy": True}\n')
        return cases

    def valid_result(self,case):
        return {**case,'status':'VALID_EPISODE','metric_eligible':True,'success':False,'source_manifest_sha256':self.source,
                'mujoco_warnings':{},'wall_seconds':2,'api':{'estimated_cost_usd':0,'unpriced_requests':0},
                'not_formal_metrics':True}

    def test_driver_resume_skips_valid_failure_and_never_repeats_paid_worker(self):
        import campaign
        cases=self.setup_driver();case1=self.root/'pilot/case_01';case1.mkdir(parents=True)
        first=self.valid_result(cases[0]);m.write(case1/'result.json',first)
        self.common.append(self.root/'pilot/episodes.jsonl',first)
        called=[]
        def fake_run(root,output,argv,deadline,on_poll):
            # A closed offline fixture represents the worker; no model or HTTP.
            case=next(c for c in cases if str(c['task_index'])==argv[argv.index('--task-index')+1])
            called.append((case['task_index'],case['init_index']))
            result=self.valid_result(case);Path(output).mkdir();m.write(Path(output)/'result.json',result);return result
        fcntl=SimpleNamespace(flock=lambda *args:None,LOCK_EX=1,LOCK_NB=2,LOCK_UN=3)
        protocol=SimpleNamespace(TASK_CAPS={'libero_goal':300,'libero_spatial':220})
        reporting=SimpleNamespace(generate=lambda *args,**kwargs:{'integrity_issues':[]})
        argv=['campaign.py','--run-root',str(self.root),'--mode','pilot','--max-spend-usd','.2','--resume']
        with patch.dict(sys.modules,{'fcntl':fcntl,'protocol':protocol,'evaluation_report':reporting}),patch.object(self.common,'run_worker',fake_run),patch.object(sys,'argv',argv),redirect_stdout(io.StringIO()):
            self.assertEqual(campaign.main(),0)
            before=m.sha(self.root/'pilot/episodes.jsonl')
            self.assertEqual(campaign.main(),0)
        self.assertEqual(called,[(0,25),(43,3)])
        self.assertEqual(before,m.sha(self.root/'pilot/episodes.jsonl'))
        self.assertEqual(m.read(self.root/'PILOT_COMPLETE.json')['successes'],0)
        self.assertEqual(len(m.lines(self.root/'PILOT_ATTEMPTS.jsonl')),3)

    def test_driver_exits_78_on_budget_stop_without_starting_worker(self):
        import campaign
        self.setup_driver()
        fcntl=SimpleNamespace(flock=lambda *args:None,LOCK_EX=1,LOCK_NB=2,LOCK_UN=3)
        protocol=SimpleNamespace(TASK_CAPS={'libero_goal':300,'libero_spatial':220})
        reporting=SimpleNamespace(generate=lambda *args,**kwargs:{'integrity_issues':[]})
        argv=['campaign.py','--run-root',str(self.root),'--mode','pilot','--max-spend-usd','.00001']
        with patch.dict(sys.modules,{'fcntl':fcntl,'protocol':protocol,'evaluation_report':reporting}),patch.object(self.common,'run_worker') as worker,patch.object(sys,'argv',argv),redirect_stdout(io.StringIO()) as out:
            self.assertEqual(campaign.main(),78)
            worker.assert_not_called()
        self.assertEqual(out.getvalue(),'额度不够\n')

    def test_corrupted_duplicate_scored_rows_block_resume(self):
        cases=self.setup_driver();path=self.root/'pilot/case_01';path.mkdir(parents=True)
        result=self.valid_result(cases[0]);m.write(path/'result.json',result)
        for i in range(2):self.common.append(self.root/'pilot/episodes.jsonl',result)
        with self.assertRaisesRegex(RuntimeError,'Duplicate'):m.validate_rows(self.root,'pilot',cases)

    def test_stale_budget_marker_cannot_hide_a_new_receipt_or_code_fault(self):
        output=self.stopped_output();value=m.read(output/'result.json')
        value['started_utc']='2026-10-24T00:00:00+00:00';value['completed_utc']='2026-10-24T00:00:03+00:00'
        self.assertIsNone(m.credit_reason(self.root,output,value))

    def test_budget_reason_cannot_hide_numerical_warning_or_watchdog(self):
        output=self.stopped_output();value=m.read(output/'result.json')
        for change in ({'mujoco_warnings':{'BADQPOS':1}},{'worker_exit':124}):
            self.assertIsNone(m.credit_reason(self.root,output,{**value,**change}))

    def test_completed_pilot_does_not_require_formal_resume_on_first_launch(self):
        import campaign
        cases=self.setup_driver();m.write(self.root/'tasks.json',[{'family':'libero_spatial'} for i in range(80)])
        for index,case in enumerate(cases,1):m.write(self.root/'pilot'/f'case_{index:02d}'/'result.json',self.valid_result(case))
        self.common.append(self.root/'budget_history/ALL_ATTEMPTS.jsonl',{'mode':'pilot'})
        fcntl=SimpleNamespace(flock=lambda *args:None,LOCK_EX=1,LOCK_NB=2,LOCK_UN=3)
        protocol=SimpleNamespace(TASK_CAPS={'libero_goal':300,'libero_spatial':220})
        reporting=SimpleNamespace(generate=lambda *args,**kwargs:{'integrity_issues':[]})
        argv=['campaign.py','--run-root',str(self.root),'--mode','formal','--max-spend-usd','.00001']
        with patch.dict(sys.modules,{'fcntl':fcntl,'protocol':protocol,'evaluation_report':reporting}),patch.object(sys,'argv',argv),redirect_stdout(io.StringIO()):
            import b2_campaign
            with patch.object(b2_campaign,'formal_gate'),patch.object(self.common,'run_worker') as worker:
                self.assertEqual(campaign.main(),78)
                worker.assert_not_called()

if __name__=='__main__':unittest.main(verbosity=2)
