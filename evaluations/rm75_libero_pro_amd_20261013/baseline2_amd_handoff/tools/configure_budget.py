"""Record a verified allocated balance before any paid pilot; no API requests."""
import argparse
from pathlib import Path
from cost_accounting import amount,policy,now
from handoff_common import write
p=argparse.ArgumentParser();p.add_argument('--run-root',required=True)
p.add_argument('--verified-balance-usd',required=True,type=float);p.add_argument('--safety-reserve-usd',type=float,default=5)
p.add_argument('--allocation-usd',type=float);p.add_argument('--pilot-ceiling-usd',type=float,default=.20)
p.add_argument('--max-projected-days',type=float,required=True);p.add_argument('--balance-source',required=True)
p.add_argument('--exclusive-allocation-confirmed',action='store_true',required=True)
a=p.parse_args();root=Path(a.run_root).resolve();file=root/'BUDGET_POLICY.json'
if file.exists():raise RuntimeError('Preserve the existing funding record; changes require an explicitly reviewed new funding version')
balance=amount(a.verified_balance_usd);reserve=amount(a.safety_reserve_usd)
allocation=amount(a.allocation_usd) if a.allocation_usd is not None else balance-reserve
if not 0<allocation<=balance-reserve:raise RuntimeError('Allocation must fit verified balance after reserve')
if not 0<amount(a.pilot_ceiling_usd)<=allocation or not 0<amount(a.max_projected_days):raise RuntimeError('Invalid pilot/time ceiling')
write(file,{'model':'jev-1.13.0','verified_opening_balance_usd':float(balance),'safety_reserve_usd':float(reserve),
    'allocation_usd':float(allocation),'pilot_ceiling_usd':a.pilot_ceiling_usd,'max_projected_days':a.max_projected_days,
    'balance_source':a.balance_source,'verified_at_beijing':now(),'exclusive_allocation_confirmed':True,
    'input_price_usd_per_million':.042,'provider_balance_live_verified':False})
policy(root);print({'status':'FUNDED_ALLOCATION_RECORDED','allocation_usd':float(allocation),'paid_calls':0})
