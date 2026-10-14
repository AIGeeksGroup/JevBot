"""Regression tests for a real zero-control planning-failure cost distortion."""
import argparse
import sys
import tempfile
import unittest
from pathlib import Path

p=argparse.ArgumentParser();p.add_argument('--tools',default=str(Path(__file__).resolve().parent));args,rest=p.parse_known_args()
sys.path.insert(0,args.tools)
import cost_accounting as c

class ForecastUnits(unittest.TestCase):
    def setUp(self):
        scratch=Path.cwd()/'.baseline2_forecast_test_scratch'
        scratch.mkdir(exist_ok=True)
        self.tmp=tempfile.TemporaryDirectory(dir=scratch)
        self.root=Path(self.tmp.name)
        assert self.root.resolve().is_relative_to(scratch.resolve())
        c.write(self.root/'BUDGET_POLICY.json',dict(model='jev-1.13.0',exclusive_allocation_confirmed=True,
            verified_opening_balance_usd=1000,allocation_usd=900,safety_reserve_usd=10,
            input_price_usd_per_million=.042,verified_at_beijing='fixture',max_projected_days=100))
        self.cases=[{'family':'libero_goal'}]
    def tearDown(self):self.tmp.cleanup()
    def row(self,cost,steps,family='libero_goal',eligible=True):
        return dict(status='VALID_EPISODE',metric_eligible=eligible,family=family,wall_seconds=10,
            api={'estimated_cost_usd':cost},control={'control_steps':steps})
    def test_planning_cost_is_fixed_not_action_unit(self):
        result=c.forecast(self.root,self.cases,[self.row(.003,300),self.row(.001,0)])
        self.assertAlmostEqual(result['measured_max_cost_per_control_step_usd'],.00001)
        self.assertAlmostEqual(result['action_cap_planning_cost_usd'],.004)
        self.assertEqual(result['planning_only_samples'],1)
    def test_only_planning_failures_cannot_authorize_formal_budget(self):
        with self.assertRaisesRegex(c.BudgetFault,'No measured executed controls'):
            c.forecast(self.root,self.cases,[self.row(.001,0)])
        result=c.read(self.root/'BUDGET_TIME_FORECAST.json')
        self.assertIsNone(result['action_cap_planning_cost_usd'])
        self.assertFalse(result['budget_sufficient_for_current_plan'])
    def test_positive_control_samples_keep_existing_cap_formula(self):
        result=c.forecast(self.root,self.cases,[self.row(.003,300),self.row(.004,200)])
        self.assertAlmostEqual(result['action_cap_planning_cost_usd'],.006)
        self.assertAlmostEqual(result['planning_cost_with_reserve_usd'],.0075)
    def test_zero_step_family_does_not_claim_controlled_coverage(self):
        rows=[self.row(.003,300,f) for f in ('libero_goal','libero_spatial','libero_object')]
        rows.append(self.row(.001,0,'libero_10'))
        result=c.forecast(self.root,self.cases,rows)
        self.assertEqual(len(result['observed_families']),4)
        self.assertFalse(result['full_family_coverage'])
    def test_invalid_control_count_cannot_be_silently_imputed(self):
        for steps in (-1,True,None,1.5):
            with self.subTest(steps=steps),self.assertRaises(c.BudgetFault):
                c.forecast(self.root,self.cases,[self.row(.003,steps)])
    def test_unpriced_receipt_still_blocks_after_planning(self):
        state=c.state(self.root);state['unpriced_requests']=1
        c.write(self.root/'API_COST_STATE.json',state)
        with self.assertRaisesRegex(c.BudgetFault,'Unpriced calls'):
            c.forecast(self.root,self.cases,[self.row(.003,300)])
    def test_noneligible_infrastructure_failure_is_not_model_sample(self):
        result=c.forecast(self.root,self.cases,[self.row(.003,300),self.row(4,1,eligible=False)])
        self.assertEqual(result['complete_samples'],1)
        self.assertAlmostEqual(result['action_cap_planning_cost_usd'],.003)

unittest.main(argv=[sys.argv[0],*rest],verbosity=2)
