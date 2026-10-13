"""Single-worker receipt accounting, declared-balance guards, and forecasts.

No balance endpoint is invented: opening balance is operator-verified. Receipts
include every cloud attempt, including diagnostic and infrastructure failures.
"""
from datetime import datetime,timedelta,timezone
from decimal import Decimal
from contextlib import contextmanager
import hashlib
import json
import math
import os
import threading
from pathlib import Path
from handoff_common import limit_threads,read,write,append
limit_threads()
RATE=Decimal('0.042');MAX_REQUEST_COST=Decimal(65536)*RATE/Decimal(1000000)
CAPS={'libero_spatial':220,'libero_object':280,'libero_goal':300,'libero_10':520}

class BudgetFault(RuntimeError):pass
_thread_lock=threading.RLock()

@contextmanager
def receipt_lock(root):
    # Reader/writer sections cover receipt + checkpoint together. Never hold
    # this lock while waiting for HTTPS or model inference.
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    with _thread_lock, (root/'api_accounting.lock').open('a') as file:
        if os.name=='posix':
            import fcntl
            fcntl.flock(file,fcntl.LOCK_EX)
        try:yield
        finally:
            if os.name=='posix':fcntl.flock(file,fcntl.LOCK_UN)

def now():return datetime.now(timezone(timedelta(hours=8))).isoformat()
def amount(value):
    if type(value) not in (int,float,str,Decimal):raise BudgetFault('Invalid financial value type')
    try:result=Decimal(str(value))
    except Exception:raise BudgetFault('Invalid financial value') from None
    if not result.is_finite() or result<0:raise BudgetFault('Nonfinite/negative financial value')
    return result

def policy(root):
    file=Path(root)/'BUDGET_POLICY.json'
    if not file.exists():raise BudgetFault('No operator-verified balance/allocation policy; no paid call allowed')
    value=read(file)
    if value.get('model')!='jev-1.13.0' or value.get('exclusive_allocation_confirmed') is not True:
        raise BudgetFault('Pinned model and exclusive funded allocation confirmation required')
    balance=amount(value['verified_opening_balance_usd']);reserve=amount(value['safety_reserve_usd'])
    allocation=amount(value['allocation_usd'])
    if not 0<allocation<=balance-reserve:raise BudgetFault('Allocation exceeds verified balance minus reserve')
    if amount(value.get('input_price_usd_per_million'))!=RATE:raise BudgetFault('Price changed; review code/quote before calling')
    return value

def state(root):
    root=Path(root);file=root/'API_COST_STATE.json';ledger=root/'api_cost_ledger.jsonl'
    size=ledger.stat().st_size if ledger.exists() else 0
    if not file.exists():
        if size:raise BudgetFault('Cost ledger exists without its checkpoint; preserve and reconcile before recovery')
        return {'schema':1,'requests':0,'priced_requests':0,'unpriced_requests':0,'input_tokens':0,'output_tokens':0,
                'known_spend_usd':'0','ledger_bytes':0,'last_output':None,'last_request_index':0}
    value=read(file)
    if value['ledger_bytes']!=size:raise BudgetFault('Cost ledger/checkpoint differ; preserve and reconcile, no automatic reset')
    return value

def _budget_status(root,allow_missing=False):
    root=Path(root)
    if allow_missing and not (root/'BUDGET_POLICY.json').exists():return {'configured':False,'known_spend_usd':0,
        'remaining_allocation_usd':None,'unpriced_requests':0,'provider_balance_live_verified':False}
    cfg=policy(root);s=state(root);spent=amount(s['known_spend_usd']);remaining=amount(cfg['allocation_usd'])-spent
    return {'configured':True,'verified_opening_balance_usd':float(amount(cfg['verified_opening_balance_usd'])),
        'allocation_usd':float(amount(cfg['allocation_usd'])),'safety_reserve_usd':float(amount(cfg['safety_reserve_usd'])),
        'known_spend_usd':float(spent),'remaining_allocation_usd':float(remaining),
        'expected_account_balance_usd':float(amount(cfg['verified_opening_balance_usd'])-spent),
        'requests':s['requests'],'input_tokens':s['input_tokens'],'output_tokens':s['output_tokens'],
        'unpriced_requests':s['unpriced_requests'],'provider_balance_live_verified':False,
        'verified_at_beijing':cfg['verified_at_beijing'],'active_request':read(root/'ACTIVE_API_REQUEST.json') if (root/'ACTIVE_API_REQUEST.json').exists() else None,
        'basis':'Operator-verified opening balance plus all locally recorded receipts; other account spend must be excluded.'}

def budget_status(root,allow_missing=False):
    with receipt_lock(root):return _budget_status(root,allow_missing)

def context(client):
    if client.transport is not None:return None
    value=os.environ.get('BASELINE2_ROOT')
    if not value:raise BudgetFault('Cloud campaign root is required; no unaccounted paid request allowed')
    root=Path(value).resolve()
    if client.log_path is None:raise BudgetFault('Real cloud request requires a persistent receipt file')
    output=Path(client.log_path).resolve()
    if not output.is_relative_to(root):raise BudgetFault('Receipt output lies outside the owned campaign')
    return root,output

def before_request(client):
    ctx=context(client)
    if ctx is None:return
    root,output=ctx
    with receipt_lock(root):_before_request(client,root,output)

def _before_request(client,root,output):
    cfg=policy(root);s=state(root)
    active=root/'ACTIVE_API_REQUEST.json'
    if active.exists() and read(active).get('status')!='RECEIPT_SAVED':
        raise BudgetFault('An interrupted API request has no closed receipt; reconcile before any paid recovery')
    if s['unpriced_requests']:raise BudgetFault('An earlier request has no verified price; paid continuation refused')
    remaining=amount(cfg['allocation_usd'])-amount(s['known_spend_usd'])
    local=os.environ.get('BASELINE2_EPISODE_SPEND_LIMIT_USD')
    if local is None:raise BudgetFault('Missing episode spending ceiling')
    local_remaining=amount(local)-Decimal(client.input_tokens)*RATE/Decimal(1000000)
    if min(remaining,local_remaining)<MAX_REQUEST_COST:
        write(root/'BUDGET_LIMIT.json',{'status':'STOP_BEFORE_NEXT_REQUEST','metric_failure':False,
            'remaining_allocation_usd':float(remaining),'request_reserve_usd':float(MAX_REQUEST_COST),'beijing':now()})
        raise BudgetFault('Insufficient declared funds for one maximum-context request; no HTTP sent')
    write(root/'ACTIVE_API_REQUEST.json',{'status':'IN_FLIGHT_OR_TRANSPORT_SETUP','output':str(output),
        'request_index':client.requests+1,'reserved_usd':float(MAX_REQUEST_COST),'started_beijing':now()})

def after_response(client,event):
    ctx=context(client)
    if ctx is None:return
    root,output=ctx
    with receipt_lock(root):_after_response(client,event,root,output)

def _after_response(client,event,root,output):
    s=state(root);index=event['request_index']
    if s['last_output']==str(output) and index!=s['last_request_index']+1:
        raise BudgetFault('Noncontiguous/duplicate billed request index; preserve receipts')
    if s['last_output']!=str(output) and index!=1:raise BudgetFault('A new receipt stream must start at request1')
    usage=event.get('receipt_usage') or (event.get('response') or {}).get('usage')
    valid=(isinstance(usage,dict) and all(type(usage.get(k)) is int and usage[k]>=0 for k in ('input_tokens','output_tokens'))
           and (event.get('response') or {}).get('model')==client.model)
    inputs=usage['input_tokens'] if valid else 0;outputs=usage['output_tokens'] if valid else 0
    cost=Decimal(inputs)*RATE/Decimal(1000000)
    receipt={'request_key':hashlib.sha256((str(output)+':'+str(index)).encode()).hexdigest(),
        'output':str(output),'request_index':index,'model':client.model,'input_tokens':inputs,'output_tokens':outputs,
        'estimated_cost_usd':str(cost),'price_verified':valid,'request_status':event.get('status'),
        'http_status':event.get('http_status'),'http_wall_seconds':event.get('http_wall_seconds'),'beijing':now()}
    append(root/'api_cost_ledger.jsonl',receipt)
    s.update(requests=s['requests']+1,priced_requests=s['priced_requests']+int(valid),
        unpriced_requests=s['unpriced_requests']+int(not valid),input_tokens=s['input_tokens']+inputs,
        output_tokens=s['output_tokens']+outputs,known_spend_usd=str(amount(s['known_spend_usd'])+cost),
        ledger_bytes=(root/'api_cost_ledger.jsonl').stat().st_size,last_output=str(output),last_request_index=index,
        updated_beijing=now())
    write(root/'API_COST_STATE.json',s)
    write(root/'ACTIVE_API_REQUEST.json',{'status':'RECEIPT_SAVED','request_index':index,'output':str(output),'beijing':now()})
    if not valid:raise BudgetFault('Missing/invalid token/model receipt; billed amount uncertain, stop')
    if amount(s['known_spend_usd'])>amount(policy(root)['allocation_usd']):
        raise BudgetFault('Receipt exceeds declared funds; stop and inspect provider token contract')

def forecast(root,remaining_cases,samples):
    cfg=policy(root);b=budget_status(root)
    valid=[row for row in samples if row.get('status')=='VALID_EPISODE' and row.get('metric_eligible') is True]
    if not valid:raise BudgetFault('No complete measured episodes for budget/time planning')
    costs=[float(amount((row.get('api') or {})['estimated_cost_usd'])) for row in valid]
    mean_cost=sum(costs)/len(costs)
    normalized=max(c/max(1,row.get('control',{}).get('control_steps',0)) for c,row in zip(costs,valid))
    ordinary=mean_cost*len(remaining_cases)
    capped=normalized*sum(CAPS[case['family']] for case in remaining_cases)
    reserved=max(ordinary,capped)*1.25
    times=[row.get('queue_observed_wall_seconds',row['wall_seconds']) for row in valid]
    days=sum(times)/len(times)*len(remaining_cases)/86400
    families=sorted({row['family'] for row in valid})
    result={'estimated_remaining_cost_usd':ordinary,'action_cap_planning_cost_usd':capped,
        'planning_cost_with_reserve_usd':reserved,'remaining_allocation_usd':b['remaining_allocation_usd'],
        'projected_remaining_days':days,'max_projected_days':cfg['max_projected_days'],
        'complete_samples':len(valid),'observed_families':families,'full_family_coverage':len(families)==4,
        'budget_sufficient_for_current_plan':reserved<=b['remaining_allocation_usd'],
        'time_within_declared_plan':days<=cfg['max_projected_days'],
        'warning':'Planning estimate, not a guarantee: three pilot tasks miss Object/Long; future observations can change cost/time.'}
    write(Path(root)/'BUDGET_TIME_FORECAST.json',result)
    if b['unpriced_requests']:raise BudgetFault('Unpriced calls exist; continuation refused')
    if not result['budget_sufficient_for_current_plan']:raise BudgetFault('Measured conservative forecast exceeds available allocation; formal dispatch blocked')
    if not result['time_within_declared_plan']:raise BudgetFault('Full-episode runtime forecast exceeds declared time plan; dispatch blocked')
    return result
