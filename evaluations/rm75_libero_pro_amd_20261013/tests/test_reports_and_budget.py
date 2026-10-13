"""No GPU/simulation/API. Verify scoring and financial stop boundaries."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest.mock import patch
BASE=Path(__file__).resolve().parents[1]
TOOLS=BASE/'baseline2_amd_handoff/tools';sys.path.insert(0,str(TOOLS))
import handoff_common as common
import cost_accounting as money
import evaluation_report as report

def row(t=0,i=0,success=False):
    return {'task_index':t,'init_index':i,'metric_eligible':True,'status':'VALID_EPISODE','success':success,
        'mujoco_warnings':{},'wall_seconds':300.0,'queue_observed_wall_seconds':310.0,
        'decisions':100,'max_control_steps':300,'control':{'control_steps':300},'family':'libero_goal',
        'api':{'estimated_cost_usd':.022932798,'input_tokens':546019,'http_requests':601,'unpriced_requests':0},
        'termination':'environment_action_limit','record_video':False}

def funded(root,balance=50,allocation=45):
    common.write(root/'BUDGET_POLICY.json',{'model':'jev-1.13.0','verified_opening_balance_usd':balance,
        'allocation_usd':allocation,'safety_reserve_usd':5,'exclusive_allocation_confirmed':True,
        'input_price_usd_per_million':.042,'max_projected_days':20,'pilot_ceiling_usd':.2,
        'verified_at_beijing':'test fixture','balance_source':'offline test'})

def client(root):
    return types.SimpleNamespace(transport=None,log_path=root/'pilot/case_01/requests.jsonl',model='jev-1.13.0',requests=0,input_tokens=0)

def receipt(inputs=1000,status='PASS',model='jev-1.13.0',index=1):
    return {'request_index':index,'status':status,'response':{'model':model,'usage':{'input_tokens':inputs,'output_tokens':12}},
        'http_status':200,'http_wall_seconds':1.0}

class ReportBudgetTests(unittest.TestCase):
    def setUp(self):
        scratch=Path(os.environ.get('RM75_TEST_ROOT',BASE/'.test_scratch')).resolve();scratch.mkdir(parents=True,exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(prefix='rm75_eval_',dir=scratch);self.root=Path(self.tmp.name)
        assert self.root.resolve().is_relative_to(scratch)
        self.env=patch.dict(os.environ,{'BASELINE2_ROOT':str(self.root),'BASELINE2_EPISODE_SPEND_LIMIT_USD':'.2'})
        self.env.start()
    def tearDown(self):self.env.stop();self.tmp.cleanup()
    def ledger(self,rows,baseline=1,mode='formal'):
        path=self.root/('phases/phase1_position_task' if baseline==1 else mode)/'episodes.jsonl'
        for r in rows:common.append(path,r)
        return path
    def test_partial_count_keeps_valid_model_failure(self):
        self.ledger([row(),row(40,0,True)])
        r=report.generate(self.root,1,lifecycle='STOPPED')
        self.assertEqual(r['counts']['completed_valid'],2);self.assertEqual(r['counts']['successes'],1)
        self.assertFalse(r['complete_verified']);self.assertEqual(r['full_complete_wall']['mean_seconds'],310)
        self.assertTrue((self.root/'reports/FINAL_SUMMARY.json').exists())
    def test_infrastructure_excluded(self):
        invalid=row(1);invalid.update(metric_eligible=False,status='INFRASTRUCTURE_FAULT')
        self.ledger([row(),invalid]);r=report.generate(self.root,1)
        self.assertEqual(r['counts']['completed_valid'],1);self.assertEqual(len(r['integrity_issues']),1)
    def test_duplicates_and_wrong_scope_not_scored(self):
        self.ledger([row(),row(),row(80)])
        r=report.generate(self.root,1);self.assertEqual(r['counts']['completed_valid'],0)
        self.assertFalse(r['complete_verified']);self.assertEqual(len(r['integrity_issues']),2)
    def test_mujoco_warning_excluded(self):
        x=row();x['mujoco_warnings']={'mjWARN_BADQACC':1};self.ledger([x])
        self.assertEqual(report.generate(self.root,1)['counts']['completed_valid'],0)
    def test_exact_4000_and_matching_proof_required(self):
        rows=[row(t,i,success=(i==0)) for t in range(80) for i in range(50)]
        ledger=self.ledger(rows);(self.root/'COMPLETE').write_text('complete')
        marker=self.root/'COMPLETE_TWO_PERTURBATIONS.json'
        common.write(marker,{'completed':4000,'success':80,'history_sha256':'incorrect'})
        common.write(ledger.parent/'COMPLETE.json',{'status':'COMPLETE','completed':4000})
        self.assertFalse(report.generate(self.root,1)['complete_verified'])
        common.write(marker,{'completed':4000,'success':80,'history_sha256':common.sha(ledger)})
        self.assertTrue(report.generate(self.root,1,lifecycle='COMPLETE')['complete_verified'])
    def test_pilot_not_merged_into_formal(self):
        common.write(self.root/'PILOT_PREREGISTERED.json',{'cases':[{'task_index':26,'init_index':14},{'task_index':0,'init_index':25},{'task_index':43,'init_index':3}]})
        self.ledger([row(26,14)],2,'pilot')
        self.assertEqual(report.generate(self.root,2,'formal')['counts']['completed_valid'],0)
        r=report.generate(self.root,2,'pilot');self.assertEqual(r['counts']['planned'],3)
        self.assertTrue(r['diagnostic_only'])
    def test_zero_success_is_valid_pilot(self):
        cases=[(26,14),(0,25),(43,3)]
        common.write(self.root/'PILOT_PREREGISTERED.json',{'cases':[{'task_index':t,'init_index':i} for t,i in cases]})
        self.ledger([row(t,i) for t,i in cases],2,'pilot')
        common.write(self.root/'source_manifest.json',{'hashes':{}})
        common.write(self.root/'PILOT_COMPLETE.json',{'status':'COMPLETE','valid_completed':3,'successes':0,'source_manifest_sha256':common.sha(self.root/'source_manifest.json')})
        r=report.generate(self.root,2,'pilot','COMPLETE')
        self.assertTrue(r['complete_verified']);self.assertEqual(r['counts']['successes'],0)
    def test_stop_fault_cannot_be_complete(self):
        self.test_zero_success_is_valid_pilot()
        common.write(self.root/'STOPPED_FOR_INFRASTRUCTURE.json',{'error':'fixture'})
        self.assertFalse(report.generate(self.root,2,'pilot','STOPPED')['complete_verified'])
    def test_old_840_preserved_only_as_old_result(self):
        rows=[json.loads(x) for x in (BASE/'baseline1_amd_handoff/provenance/old_results/episodes.jsonl').read_text().splitlines()]
        self.ledger(rows);r=report.generate(self.root,1,lifecycle='STOPPED')
        self.assertEqual(r['counts']['completed_valid'],840);self.assertEqual(r['counts']['successes'],38)
        self.assertFalse(r['complete_verified'])
    def test_financial_types(self):
        for value in (True,-1,float('nan'),float('inf'),'not money'):
            with self.assertRaises(money.BudgetFault):money.amount(value)
    def test_policy_cannot_allocate_reserve(self):
        funded(self.root,50,46)
        with self.assertRaises(money.BudgetFault):money.policy(self.root)
    def test_unfunded_blocks_before_send(self):
        with self.assertRaises(money.BudgetFault):money.before_request(client(self.root))
        self.assertFalse((self.root/'ACTIVE_API_REQUEST.json').exists())
    def test_maximum_request_reserve_blocks(self):
        funded(self.root);os.environ['BASELINE2_EPISODE_SPEND_LIMIT_USD']='.001'
        with self.assertRaises(money.BudgetFault):money.before_request(client(self.root))
        self.assertEqual(money.budget_status(self.root)['requests'],0)
    def test_fault_receipt_still_billed_and_pilot_in_total(self):
        funded(self.root);c=client(self.root);money.before_request(c);c.requests=1
        money.after_response(c,receipt(status='INFRASTRUCTURE_FAULT'))
        b=money.budget_status(self.root);self.assertEqual(b['requests'],1)
        self.assertAlmostEqual(b['known_spend_usd'],.000042)
        c.log_path=self.root/'formal/task_000_init_00/requests.jsonl';c.requests=0
        money.before_request(c);c.requests=1;money.after_response(c,receipt(2000))
        self.assertAlmostEqual(money.budget_status(self.root)['known_spend_usd'],.000126)
    def test_duplicate_receipt_rejected(self):
        funded(self.root);c=client(self.root);money.before_request(c);c.requests=1;money.after_response(c,receipt())
        with self.assertRaises(money.BudgetFault):money.after_response(c,receipt())
        self.assertEqual(money.budget_status(self.root)['requests'],1)
    def test_missing_usage_blocks_and_not_zero_cost_success(self):
        funded(self.root);c=client(self.root);money.before_request(c);c.requests=1
        with self.assertRaises(money.BudgetFault):money.after_response(c,{'request_index':1,'status':'INFRASTRUCTURE_FAULT'})
        self.assertEqual(money.budget_status(self.root)['unpriced_requests'],1)
        with self.assertRaises(money.BudgetFault):money.before_request(c)
    def test_interrupted_inflight_blocks(self):
        funded(self.root);c=client(self.root);money.before_request(c)
        with self.assertRaisesRegex(money.BudgetFault,'interrupted'):money.before_request(c)
    def test_live_inflight_request_is_not_reported_as_fault(self):
        funded(self.root);money.before_request(client(self.root))
        self.assertEqual(report.generate(self.root,2,lifecycle='RUNNING')['integrity_issues'],[])
        self.assertTrue(report.generate(self.root,2,lifecycle='STOPPED')['integrity_issues'])
    def test_lost_checkpoint_cannot_reset_cost(self):
        funded(self.root);common.append(self.root/'api_cost_ledger.jsonl',{'fixture':'receipt'})
        with self.assertRaises(money.BudgetFault):money.budget_status(self.root)
    def test_fifty_dollars_not_claimed_sufficient(self):
        funded(self.root)
        with self.assertRaisesRegex(money.BudgetFault,'exceeds'):money.forecast(self.root,[{'family':'libero_goal'}]*4000,[row()])
        f=common.read(self.root/'BUDGET_TIME_FORECAST.json');self.assertFalse(f['budget_sufficient_for_current_plan'])
        self.assertAlmostEqual(f['estimated_remaining_cost_usd'],91.731192)
    def test_time_stop_uses_complete_wall_not_partial(self):
        funded(self.root,1000,995);p=common.read(self.root/'BUDGET_POLICY.json');p['max_projected_days']=1;common.write(self.root/'BUDGET_POLICY.json',p)
        with self.assertRaisesRegex(money.BudgetFault,'time plan'):money.forecast(self.root,[{'family':'libero_goal'}]*4000,[row()])
    def test_transient_receipt_checkpoint_protected_from_reader(self):
        funded(self.root);entered=threading.Event();observed=[]
        def writer():
            with money.receipt_lock(self.root):
                common.append(self.root/'api_cost_ledger.jsonl',{'fixture':'receipt'});entered.set();time.sleep(.04)
                value={'requests':1,'priced_requests':1,'unpriced_requests':0,'input_tokens':1,'output_tokens':0,
                    'known_spend_usd':'0.000000042','ledger_bytes':(self.root/'api_cost_ledger.jsonl').stat().st_size,'last_output':'fixture','last_request_index':1}
                common.write(self.root/'API_COST_STATE.json',value)
        t=threading.Thread(target=writer);t.start();entered.wait()
        observed.append(money.budget_status(self.root));t.join()
        self.assertEqual(observed[0]['requests'],1)
    def test_missing_result_exit_zero_is_infrastructure(self):
        class Process:
            pid=123
            def wait(self,timeout=None):return 0
            def poll(self):return 0
        with patch.object(common.subprocess,'Popen',return_value=Process()),patch.object(common,'identity',return_value={'pid':123,'start_ticks':'fixture'}):
            r=common.run_worker(self.root,self.root/'case',[],30)
        self.assertEqual(r['status'],'INFRASTRUCTURE_FAULT');self.assertFalse(r['metric_eligible'])
    def test_no_formal_bypass_option_in_source(self):
        text=(TOOLS/'b2_campaign.py').read_text()
        self.assertNotIn('owner-reviewed-budget-estimate',text);self.assertIn("formal_gate(root,source)",text)
        self.assertIn('on_poll=monitor',text)

if __name__=='__main__':unittest.main(verbosity=2)
