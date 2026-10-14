"""Record a bounded owner-authorized pilot allowance; never claims wallet balance."""
import argparse
from pathlib import Path
from cost_accounting import amount,policy,now
from handoff_common import write

p=argparse.ArgumentParser()
p.add_argument('--run-root',required=True)
p.add_argument('--ceiling-usd',required=True)
p.add_argument('--owner-authorized',action='store_true',required=True)
p.add_argument('--budget-source',required=True)
a=p.parse_args();root=Path(a.run_root).resolve()
if not (root/'MIGRATION_PROVENANCE.json').is_file():
    raise RuntimeError('Prepare a new owned evaluation root before configuring its allowance')
file=root/'BUDGET_POLICY.json'
if file.exists():raise RuntimeError('Preserve existing funding policy and all receipts; no overwrite or reset')
ceiling=amount(a.ceiling_usd)
if not 0<ceiling<=amount('0.50'):
    raise RuntimeError('Bounded pilot allowance must be positive and at most USD0.50')
if not a.budget_source.strip():raise RuntimeError('Record the owner authorization source')
write(file,{'model':'jev-1.13.0','funding_basis':'OWNER_AUTHORIZED_PILOT_ALLOWANCE',
    'verified_opening_balance_usd':None,'safety_reserve_usd':0,'allocation_usd':float(ceiling),
    'owner_authorized_pilot_ceiling_usd':float(ceiling),'pilot_ceiling_usd':float(ceiling),
    'max_projected_days':1,'balance_source':a.budget_source,'verified_at_beijing':now(),
    'exclusive_allocation_confirmed':True,'pilot_only_authorization':True,
    'provider_balance_live_verified':False,'input_price_usd_per_million':.042,'formal_launch_authorized':False})
policy(root)
print({'status':'OWNER_PILOT_ALLOWANCE_RECORDED','ceiling_usd':float(ceiling),'provider_balance_usd':None,'formal_allowed':False,'paid_calls':0})
