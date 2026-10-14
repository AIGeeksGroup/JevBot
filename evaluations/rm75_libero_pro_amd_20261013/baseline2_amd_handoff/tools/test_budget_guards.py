"""Critical funding regressions; no simulation, network, or model calls."""
import argparse,json,os,sys,tempfile,unittest,subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
p=argparse.ArgumentParser();p.add_argument('--tools',default=str(Path(__file__).resolve().parent));a,rest=p.parse_known_args()
sys.path.insert(0,a.tools)
import cost_accounting as c

class TrialBudget(unittest.TestCase):
    def setUp(self):
        scratch=Path.cwd()/'.baseline2_budget_test_scratch';scratch.mkdir(exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=scratch);self.root=Path(self.tmp.name)
        assert self.root.resolve().is_relative_to(scratch.resolve())
        self.cfg=dict(model='jev-1.13.0',funding_basis='OWNER_AUTHORIZED_PILOT_ALLOWANCE',verified_opening_balance_usd=None,
            allocation_usd=.5,safety_reserve_usd=0,owner_authorized_pilot_ceiling_usd=.5,pilot_ceiling_usd=.5,
            pilot_only_authorization=True,exclusive_allocation_confirmed=True,input_price_usd_per_million=.042,verified_at_beijing='fixture')
        self.save()
        self.client=SimpleNamespace(transport=None,log_path=self.root/'pilot/case_01/requests.jsonl',input_tokens=0,requests=0,model='jev-1.13.0')
    def tearDown(self):self.tmp.cleanup()
    def save(self):c.write(self.root/'BUDGET_POLICY.json',self.cfg)
    def test_budget_is_not_a_fabricated_wallet_balance(self):
        report=c.budget_status(self.root)
        self.assertIsNone(report['verified_opening_balance_usd']);self.assertIsNone(report['expected_account_balance_usd'])
        self.assertEqual(report['remaining_allocation_usd'],.5)
    def test_allowance_cannot_exceed_latest_user_ceiling(self):
        self.cfg.update(allocation_usd=.51,owner_authorized_pilot_ceiling_usd=.51);self.save()
        with self.assertRaises(c.BudgetFault):c.policy(self.root)
    def test_allowance_cannot_claim_an_unverified_balance(self):
        self.cfg['verified_opening_balance_usd']=50;self.save()
        with self.assertRaises(c.BudgetFault):c.policy(self.root)
    def test_trial_authorization_must_be_explicit(self):
        self.cfg['pilot_only_authorization']=False;self.save()
        with self.assertRaises(c.BudgetFault):c.policy(self.root)
    def test_allowance_cannot_send_formal_calls(self):
        with patch.dict(os.environ,BASELINE2_ROOT=str(self.root),BASELINE2_CAMPAIGN_MODE='formal',BASELINE2_EPISODE_SPEND_LIMIT_USD='.5'):
            with self.assertRaises(c.BudgetFault):c.before_request(self.client)
        self.assertFalse((self.root/'ACTIVE_API_REQUEST.json').exists())
    def test_cost_reservation_refuses_the_next_request_before_overspend(self):
        state=c.state(self.root);state['known_spend_usd']='0.499';c.write(self.root/'API_COST_STATE.json',state)
        with patch.dict(os.environ,BASELINE2_ROOT=str(self.root),BASELINE2_CAMPAIGN_MODE='pilot',BASELINE2_EPISODE_SPEND_LIMIT_USD='.5'):
            with self.assertRaises(c.BudgetFault):c.before_request(self.client)
        self.assertFalse((self.root/'ACTIVE_API_REQUEST.json').exists())
    def test_priced_infrastructure_attempt_is_charged_and_retained(self):
        with patch.dict(os.environ,BASELINE2_ROOT=str(self.root),BASELINE2_CAMPAIGN_MODE='pilot',BASELINE2_EPISODE_SPEND_LIMIT_USD='.5'):
            c.before_request(self.client)
            c.after_response(self.client,dict(request_index=1,status='INFRASTRUCTURE_FAULT',response={'model':'jev-1.13.0','usage':{'input_tokens':1000,'output_tokens':0}}))
        report=c.budget_status(self.root)
        self.assertEqual(report['known_spend_usd'],.000042);self.assertEqual(report['requests'],1)
    def test_unpriced_attempt_blocks_continuation(self):
        with patch.dict(os.environ,BASELINE2_ROOT=str(self.root),BASELINE2_CAMPAIGN_MODE='pilot',BASELINE2_EPISODE_SPEND_LIMIT_USD='.5'):
            c.before_request(self.client)
            with self.assertRaises(c.BudgetFault):c.after_response(self.client,dict(request_index=1,status='INFRASTRUCTURE_FAULT'))
            with self.assertRaises(c.BudgetFault):c.before_request(self.client)
        self.assertEqual(c.budget_status(self.root)['unpriced_requests'],1)

    def test_pilot_allowance_cannot_sign_formal_review(self):
        response=subprocess.run([sys.executable,str(Path(a.tools)/'approve_formal.py'),
            '--run-root',str(self.root),'--reviewer','fixture',
            '--confirm-video-and-control-review','--confirm-no-unresolved-code-bugs'],capture_output=True,text=True)
        self.assertNotEqual(response.returncode,0)
        self.assertIn('Pilot-only allowance cannot authorize formal review',response.stderr)
        self.assertFalse((self.root/'FORMAL_READY.json').exists())

unittest.main(argv=[sys.argv[0],*rest],verbosity=2)
