"""Offline funding revisions and explicit budget-only recovery; no HTTP imports."""
import argparse
import base64
from contextlib import contextmanager
from datetime import datetime,timezone
from decimal import Decimal
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import sys
import uuid

HERE=Path(__file__).resolve().parent
STOP='INSUFFICIENT_CREDIT.json'
VERSION='baseline2-budget-resume-v1'
THREADS=('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS',
         'MAX_JOBS','LP_NUM_THREADS','NUMBA_NUM_THREADS','RAYON_NUM_THREADS','TORCHINDUCTOR_COMPILE_THREADS')
for name in THREADS:os.environ[name]='1'
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',
                  TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1')

def read(path):return json.loads(Path(path).read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def now():return datetime.now(timezone.utc).isoformat()
def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+'.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2);f.flush();os.fsync(f.fileno())
    tmp.replace(path)
def lines(path):
    path=Path(path)
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()] if path.exists() else []
def amount(value):
    if isinstance(value,bool):raise ValueError('Boolean financial value')
    try:result=Decimal(str(value))
    except Exception:raise ValueError('Invalid financial value') from None
    if not result.is_finite() or result<0:raise ValueError('Nonfinite/negative financial value')
    return result
def inside(root,path):
    root=Path(root).resolve();p=Path(path)
    p=(root/p).resolve() if not p.is_absolute() else p.resolve()
    p.relative_to(root)
    return p

def verify_release():
    manifest=read(HERE/'RELEASE_MANIFEST.json')
    for name,want in manifest['files'].items():
        if sha(inside(HERE,name))!=want:raise RuntimeError('Budget extension source changed: '+name)
    return sha(HERE/'RELEASE_MANIFEST.json')

def tools_for(root):
    p=Path(read(Path(root)/'MIGRATION_PROVENANCE.json')['package'])/'tools'
    if not p.is_dir():raise RuntimeError('Original frozen operator tools are unavailable')
    return p.resolve()

def verify_runtime(root):
    root=Path(root).resolve();manifest=read(root/'source_manifest.json')
    for name,want in manifest['hashes'].items():
        if sha(inside(root,name))!=want:raise RuntimeError('Frozen runtime changed: '+name)
    for filename,want in read(root/'migration_tool_hashes.json').items():
        if sha(filename)!=want:raise RuntimeError('Frozen original helper changed: '+filename)
    ref=read(root/'reference.json');official=Path(ref['official_code_root'])
    if sha(official/'CODE_HASHES.json')!=ref['official_code_hashes_sha256']:raise RuntimeError('Official inventory changed')
    if (official/'EXPORTED_REVISION.txt').read_text().strip()!=ref['official_code_revision']:raise RuntimeError('Official revision changed')
    for name,want in read(official/'CODE_HASHES.json').items():
        if sha(inside(official,name))!=want:raise RuntimeError('Official source changed: '+name)
    return sha(root/'source_manifest.json')

def attach(root):
    root=Path(root).resolve();release=verify_release();source=verify_runtime(root)
    value={'version':VERSION,'release_sha256':release,'extension':str(HERE),
           'source_manifest_sha256':source,'attached_utc':now(),
           'policy_inputs_controller_physics_scoring_changed':False}
    marker=root/'BUDGET_CONTROL_BINDING.json'
    if marker.exists():
        old=read(marker)
        for key in ('version','release_sha256','extension','source_manifest_sha256'):
            if old[key]!=value[key]:raise RuntimeError('Budget binding already exists for another version; no overwrite')
        return old
    write(marker,value);return value

def verify_binding(root):
    root=Path(root).resolve();binding=read(root/'BUDGET_CONTROL_BINDING.json')
    if binding['version']!=VERSION or Path(binding['extension']).resolve()!=HERE:raise RuntimeError('Unexpected budget extension path/version')
    if binding['release_sha256']!=verify_release():raise RuntimeError('Budget extension differs from attached version')
    if binding['source_manifest_sha256']!=verify_runtime(root):raise RuntimeError('Runtime differs from attached version')
    if (root/'FUNDING_CHANGE_PENDING.json').exists():raise RuntimeError('Incomplete funding transaction; run finish-funding offline')
    return binding

def helpers(root):
    root=Path(root).resolve();sys.path.insert(0,str(tools_for(root)));sys.path.insert(0,str(root))
    return importlib.import_module('cost_accounting'),importlib.import_module('handoff_common')

def ensure_no_worker(root):
    active=Path(root)/'active_worker.json'
    if active.exists():
        pid=read(active).get('pid')
        if pid and (Path('/proc')/str(pid)).exists():raise RuntimeError('Worker PID still exists; inspect, never start or fund a second worker')

@contextmanager
def idle_lock(root):
    import fcntl
    root=Path(root).resolve()
    with (root/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        ensure_no_worker(root)
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)

CREDIT_CODES={'insufficient_quota','insufficient_balance','insufficient_credit','insufficient_credits',
              'insufficient_funds','credit_exhausted','credits_exhausted','balance_exhausted',
              'payment_required','billing_hard_limit_reached'}

def provider_credit(event):
    """A generic 403/429 is NOT evidence of insufficient credit."""
    status=event.get('http_status')
    if status==402:return True
    if status not in (400,403,409,429):return False
    try:body=json.loads(base64.b64decode(event['raw_response_base64'],validate=True))
    except (KeyError,ValueError,TypeError):return False
    if not isinstance(body,dict):return False
    error=body.get('error',body)
    if not isinstance(error,dict):return False
    return any(str(error.get(key,'')).lower() in CREDIT_CODES for key in ('code','type','reason'))

def receipt_events(output):
    file=Path(output)/'requests.jsonl'
    return lines(file) if file.exists() else []

def credit_reason(root,output=None,result=None):
    if output:
        if result and (result.get('metric_eligible') or any((result.get('mujoco_warnings') or {}).values()) or result.get('worker_exit') not in (None,0,1)):
            return None
        events=receipt_events(output)
        if events and provider_credit(events[-1]):return 'PROVIDER_INSUFFICIENT_CREDIT'
        # This exact saved marker is written before HTTP is sent. A generic
        # worker exception/timeout/numeric/HTTP failure never qualifies.
        if result and result.get('error_type')=='BudgetFault' and (Path(root)/'BUDGET_LIMIT.json').exists():
            marker=read(Path(root)/'BUDGET_LIMIT.json')
            try:
                stamp=datetime.fromisoformat(marker['beijing'])
                began=datetime.fromisoformat(result['started_utc']);ended=datetime.fromisoformat(result['completed_utc'])
                same_attempt=began<=stamp<=ended
            except (KeyError,TypeError,ValueError):same_attempt=False
            if marker.get('status')=='STOP_BEFORE_NEXT_REQUEST' and same_attempt:
                return 'DECLARED_ALLOCATION_EXHAUSTED'
    return None

def save_stop(root,mode,reason,case=None,output=None):
    root=Path(root).resolve()
    value={'status':'INSUFFICIENT_CREDIT','message':'额度不够','reason_code':reason,'mode':mode,
           'case':case,'output':str(output) if output else None,'stopped_utc':now(),
           'metric_eligible':False,'source_manifest_sha256':sha(root/'source_manifest.json'),
           'budget_policy_sha256':sha(root/'BUDGET_POLICY.json'),
           'known_spend_not_reset':True,'automatic_restart':False,'stop_id':uuid.uuid4().hex}
    if output and (Path(output)/'result.json').exists():value['result_sha256']=sha(Path(output)/'result.json')
    write(root/STOP,value);print('额度不够',flush=True);return value

def validate_rows(root,mode,cases):
    root=Path(root);rows=lines(root/mode/'episodes.jsonl');done=set();source=sha(root/'source_manifest.json')
    expected={(c['task_index'],c['init_index']) for c in cases}
    for row in rows:
        key=(row['task_index'],row['init_index'])
        if key not in expected or key in done:raise RuntimeError('Duplicate/out-of-scope valid ledger entry')
        if row.get('status')!='VALID_EPISODE' or row.get('metric_eligible') is not True or type(row.get('success')) is not bool:
            raise RuntimeError('An invalid attempt entered the scored ledger')
        if row.get('source_manifest_sha256')!=source or row.get('api',{}).get('unpriced_requests') or any(row.get('mujoco_warnings',{}).values()):
            raise RuntimeError('Result source/receipt/numeric mismatch')
        folder=root/mode/(f'case_{next(i for i,c in enumerate(cases,1) if (c["task_index"],c["init_index"])==key):02d}'
                          if mode=='pilot' else f'task_{key[0]:03d}_init_{key[1]:02d}')
        raw=read(folder/'result.json')
        for name in ('task_index','init_index','success','status','metric_eligible','source_manifest_sha256'):
            if raw.get(name)!=row.get(name):raise RuntimeError('Scored row differs from its saved result')
        done.add(key)
    return rows,done

def finish_funding(root):
    """Replay a fully staged funding transaction, never recalculate spend."""
    root=Path(root);pending=read(root/'FUNDING_CHANGE_PENDING.json');folder=inside(root,pending['record'])
    record=read(folder/'revision.json')
    binding=read(root/'BUDGET_CONTROL_BINDING.json')
    if (binding['release_sha256']!=verify_release() or record['source_manifest_sha256']!=verify_runtime(root)
        or binding['source_manifest_sha256']!=record['source_manifest_sha256']):
        raise RuntimeError('Frozen code changed during funding transaction')
    for name in ('api_cost_ledger.jsonl','API_COST_STATE.json'):
        current=sha(root/name) if (root/name).exists() else None
        if current!=record['accounting_sha256'][name]:raise RuntimeError('Accounting changed during funding review')
    current=sha(root/'BUDGET_POLICY.json')
    old=sha(folder/'old_policy.json');new=sha(folder/'new_policy.json')
    if current not in (old,new):raise RuntimeError('Funding policy drift during transaction')
    if current!=new:write(root/'BUDGET_POLICY.json',read(folder/'new_policy.json'))
    new_ready=folder/'new_formal_ready.json'
    if new_ready.exists():
        allowed={sha(folder/'old_formal_ready.json'),sha(new_ready)}
        if sha(root/'FORMAL_READY.json') not in allowed:raise RuntimeError('Formal review drift during funding transaction')
        write(root/'FORMAL_READY.json',read(new_ready))
    write(folder/'COMMITTED.json',{'status':'FUNDING_REVISION_COMMITTED','committed_utc':now(),
                                 'policy_sha256':sha(root/'BUDGET_POLICY.json')})
    write(root/'CURRENT_FUNDING_REVISION.json',{'record':str(folder),'revision_sha256':sha(folder/'revision.json')})
    (root/'FUNDING_CHANGE_PENDING.json').unlink()
    return record

def topup(root,*,balance,total_ceiling,reserve,reviewer,evidence,pilot_ceiling=None):
    root=Path(root).resolve();verify_binding(root);cost,_=helpers(root)
    with cost.receipt_lock(root):
        status=cost._budget_status(root);old=cost.policy(root);spent=amount(cost.state(root)['known_spend_usd'])
        if status['unpriced_requests'] or (status['active_request'] and status['active_request']['status']!='RECEIPT_SAVED'):
            raise RuntimeError('Unpriced/in-flight request: reconcile provider evidence before top-up/resume')
        balance,total,reserve=map(amount,(balance,total_ceiling,reserve))
        if not reviewer.strip() or not evidence.strip():raise ValueError('Reviewer and actual balance evidence required')
        if not balance>reserve or not spent<total<=spent+balance-reserve:raise ValueError('Cumulative ceiling must fit spent + newly verified balance - reserve')
        if total<amount(old['allocation_usd']):raise ValueError('Top-up cannot silently reduce the approved cumulative ceiling')
        pilot_limit=amount(pilot_ceiling if pilot_ceiling is not None else old['pilot_ceiling_usd'])
        if not 0<pilot_limit<=total:raise ValueError('Invalid cumulative pilot ceiling')
        new={**old,'funding_basis':'OPERATOR_VERIFIED_PROVIDER_BALANCE','pilot_only_authorization':False,
             'verified_opening_balance_usd':str(spent+balance),'safety_reserve_usd':str(reserve),
             'allocation_usd':str(total),'pilot_ceiling_usd':str(pilot_limit),
             'balance_source':evidence,'verified_at_beijing':cost.now(),'provider_balance_live_verified':False,
             'exclusive_allocation_confirmed':True,'verified_current_balance_usd':str(balance),
             'known_spend_at_verification_usd':str(spent),'prior_policy_sha256':sha(root/'BUDGET_POLICY.json'),
             'funding_revision_id':uuid.uuid4().hex,'reviewer':reviewer}
        folder=root/'budget_history/funding'/new['funding_revision_id'];folder.mkdir(parents=True)
        # Byte-exact archives, so prior FORMAL_READY funding hashes remain verifiable.
        shutil.copy2(root/'BUDGET_POLICY.json',folder/'old_policy.json');write(folder/'new_policy.json',new)
        record={'status':'STAGED_FUNDING_ONLY_REVISION','reviewer':reviewer,'evidence':evidence,
                'verified_current_balance_usd':str(balance),'cumulative_ceiling_usd':str(total),
                'previous_cumulative_ceiling_usd':str(old['allocation_usd']),'known_spend_usd':str(spent),
                'source_manifest_sha256':sha(root/'source_manifest.json'),'created_utc':now(),
                'accounting_sha256':{name:sha(root/name) if (root/name).exists() else None for name in ('api_cost_ledger.jsonl','API_COST_STATE.json')}}
        ready=root/'FORMAL_READY.json'
        if ready.exists():
            original=read(ready)
            if (original.get('status')!='PASS' or original.get('source_manifest_sha256')!=record['source_manifest_sha256']
                or original.get('budget_policy_sha256')!=new['prior_policy_sha256']
                or original.get('video_and_control_review_confirmed') is not True or original.get('no_unresolved_code_bugs_confirmed') is not True):
                raise RuntimeError('Original formal approval is invalid; funding update cannot create technical approval')
            shutil.copy2(ready,folder/'old_formal_ready.json')
            write(folder/'new_formal_ready.json',{**original,'budget_policy_sha256':sha(folder/'new_policy.json'),
                  'funding_only_review':{'reviewer':reviewer,'revision':str(folder),'utc':now()},
                  'funding_forecast_requires_recheck_on_resume':True})
        write(folder/'revision.json',record)
        write(root/'FUNDING_CHANGE_PENDING.json',{'record':str(folder),'staged_utc':now()})
        return finish_funding(root)

def recover_budget(root):
    """Archive only a proven unscored funding interruption. Never clear other faults."""
    root=Path(root).resolve();verify_binding(root);cost,_=helpers(root);stop=read(root/STOP)
    if stop['source_manifest_sha256']!=sha(root/'source_manifest.json'):raise RuntimeError('Source changed after funding stop')
    if sha(root/'BUDGET_POLICY.json')==stop['budget_policy_sha256']:raise RuntimeError('Record a freshly verified funding revision before resume')
    status=cost.budget_status(root)
    if status['unpriced_requests'] or (status['active_request'] and status['active_request']['status']!='RECEIPT_SAVED'):
        raise RuntimeError('Unpriced or in-flight API receipt; no paid continuation')
    output=inside(root,stop['output']) if stop.get('output') else None
    result=read(output/'result.json') if output and (output/'result.json').exists() else None
    if result:
        case=stop.get('case') or {};t,i=case.get('task_index'),case.get('init_index')
        if type(t) is not int or type(i) is not int or not (0<=t<80 and 0<=i<50):raise RuntimeError('Stopped task/init is out of scope')
        if (result.get('task_index'),result.get('init_index'))!=(t,i):raise RuntimeError('Stopped case/result identity mismatch')
        if stop['mode']=='formal':expected=root/'formal'/f'task_{t:03d}_init_{i:02d}'
        else:
            cases=read(root/'PILOT_PREREGISTERED.json')['cases']
            indices=[index for index,c in enumerate(cases,1) if (c['task_index'],c['init_index'])==(t,i)]
            if len(indices)!=1:raise RuntimeError('Stopped pilot is not one of the fixed three cases')
            expected=root/'pilot'/f'case_{indices[0]:02d}'
        if output!=expected.resolve():raise RuntimeError('Stopped output is not its canonical owned episode')
        if result.get('metric_eligible') or result.get('status')=='VALID_EPISODE':raise RuntimeError('Never replace a valid model failure/success')
        if sha(output/'result.json')!=stop.get('result_sha256'):raise RuntimeError('Stopped result changed')
        if credit_reason(root,output,result)!=stop['reason_code']:raise RuntimeError('Fault is not exclusively a funding stop')
        if any(result.get('mujoco_warnings',{}).values()):raise RuntimeError('Numerical warning requires separate diagnosis')
    if output and not result:raise RuntimeError('Missing closed worker result; cannot classify/retry safely')
    candidates=[]
    for name in ('STOPPED_FOR_INFRASTRUCTURE.json',stop['mode']+'/UNRESOLVED_FAULT.json'):
        marker=root/name
        if marker.exists():
            value=read(marker)
            if not output or not value.get('output') or Path(value['output']).resolve()!=output:raise RuntimeError('Unrelated unresolved fault blocks recovery')
            if value.get('result') and value['result'].get('error_type')!=result.get('error_type'):raise RuntimeError('Unrelated saved fault')
            candidates.append((name,marker))
    other=root/('formal' if stop['mode']=='pilot' else 'pilot')/'UNRESOLVED_FAULT.json'
    if other.exists():raise RuntimeError('Unrelated stage fault blocks recovery')
    folder=root/'budget_history/stops'/stop['stop_id']
    folder.mkdir(parents=True,exist_ok=False)
    moved=[]
    if output:
        snapshot={p.relative_to(output).as_posix():sha(p) for p in output.rglob('*') if p.is_file()}
        write(folder/'episode_files_sha256.json',snapshot)
        shutil.move(str(output),str(folder/'episode'))
        if output.with_suffix('.log').exists():shutil.move(str(output.with_suffix('.log')),str(folder/'worker.log'))
    # Legacy driver also wrote generic markers for budget faults. Archive one
    # only when it refers to this exact stopped result; never generic bypass.
    for name,marker in candidates:
        target=folder/marker.name;shutil.move(str(marker),str(target));moved.append(name)
    write(folder/'RESOLUTION.json',{'status':'FUNDING_ONLY_STOP_RESOLVED','stop':stop,
          'new_policy_sha256':sha(root/'BUDGET_POLICY.json'),'archived_markers':moved,
          'completed_scores_untouched':True,'next_step':'Explicit campaign --resume; no automatic start','utc':now()})
    shutil.move(str(root/STOP),str(folder/STOP))
    return folder

def reconcile(root,evidence_file,reviewer):
    """Close ONE explicitly provider-confirmed credit denial, retaining raw receipts."""
    root=Path(root);verify_binding(root);stop=read(root/STOP)
    if stop['reason_code']!='PROVIDER_INSUFFICIENT_CREDIT':raise RuntimeError('Only saved provider credit denials can use this command')
    output=inside(root,stop['output']);events=receipt_events(output)
    if not events or not provider_credit(events[-1]):raise RuntimeError('No explicit provider credit denial')
    event=events[-1];proof=read(evidence_file);cost,common=helpers(root)
    with cost.receipt_lock(root):
        state=cost.state(root);ledger=lines(root/'api_cost_ledger.jsonl')
        candidates=[r for r in ledger if not r.get('price_verified') and r.get('request_index')==event['request_index']]
        if state['unpriced_requests']!=1 or len(candidates)!=1:raise RuntimeError('More than one uncertain receipt; full manual accounting audit required')
        request=candidates[0]
        if Path(request['output']).resolve().parent!=output.resolve() or state['last_request_index']!=event['request_index'] or state['last_output']!=request['output']:
            raise RuntimeError('Uncertain receipt is not the exact last stopped stream')
        if (proof.get('model')!='jev-1.13.0' or proof.get('request_key')!=request['request_key']
            or proof.get('raw_response_sha256')!=event.get('raw_response_sha256')
            or proof.get('provider_confirmed') is not True or not proof.get('evidence_source') or not reviewer.strip()):
            raise RuntimeError('Provider evidence must bind the exact request/model/raw response')
        tokens=[proof.get(k) for k in ('input_tokens','output_tokens')]
        if any(type(n) is not int or n<0 for n in tokens):raise ValueError('Exact provider-confirmed token counts required')
        charged=amount(proof['charged_usd'])
        if charged!=Decimal(tokens[0])*cost.RATE/Decimal(1000000):raise ValueError('Charge differs from frozen tariff; review pricing separately')
        record={**proof,'record_type':'PROVIDER_RECEIPT_RECONCILIATION','reviewer':reviewer,'utc':now(),
                'price_verified':True,'request_key':request['request_key'],'estimated_cost_usd':str(charged)}
        common.append(root/'api_cost_ledger.jsonl',record)
        state.update(priced_requests=state['priced_requests']+1,unpriced_requests=0,
                     input_tokens=state['input_tokens']+tokens[0],output_tokens=state['output_tokens']+tokens[1],
                     known_spend_usd=str(amount(state['known_spend_usd'])+charged),
                     ledger_bytes=(root/'api_cost_ledger.jsonl').stat().st_size)
        common.write(root/'API_COST_STATE.json',state)
        return record

def adopt_legacy_stop(root,mode):
    """Recognize only an explicit saved funding stop from the previous driver."""
    root=Path(root);verify_binding(root)
    if (root/STOP).exists():raise RuntimeError('An explicit credit stop already exists')
    marker=read(root/'BUDGET_LIMIT.json') if (root/'BUDGET_LIMIT.json').exists() else {}
    fault=read(root/'STOPPED_FOR_INFRASTRUCTURE.json') if (root/'STOPPED_FOR_INFRASTRUCTURE.json').exists() else {}
    unresolved=read(root/mode/'UNRESOLVED_FAULT.json') if (root/mode/'UNRESOLVED_FAULT.json').exists() else {}
    output=fault.get('output') or unresolved.get('output')
    if output:
        output=inside(root,output);result=read(output/'result.json')
        if result.get('metric_eligible') or result.get('status')=='VALID_EPISODE':raise RuntimeError('Valid results cannot become replacement attempts')
        reason=credit_reason(root,output,result)
        if reason:return save_stop(root,mode,reason,fault.get('case') or unresolved.get('case'),output)
    financial=('Measured conservative forecast exceeds available allocation','Forecast exceeds CLI total-campaign ceiling',
               'No funds for one reserved maximum-context request')
    if (not fault and not unresolved and marker.get('status')=='BUDGET_OR_TIME_STOP'
        and any(text in marker.get('reason','') for text in financial)):
        return save_stop(root,mode,'FORECAST_OR_CEILING_INSUFFICIENT',marker.get('case'))
    raise RuntimeError('Saved fault is not proven to be a funding-only stop; preserve it for diagnosis')

def main():
    p=argparse.ArgumentParser();p.add_argument('command',choices=('attach','topup','finish-funding','recover','status','reconcile','adopt-legacy-stop'))
    p.add_argument('--run-root',required=True);p.add_argument('--verified-current-balance-usd');p.add_argument('--total-ceiling-usd')
    p.add_argument('--reserve-usd');p.add_argument('--pilot-ceiling-usd');p.add_argument('--reviewer');p.add_argument('--balance-source')
    p.add_argument('--confirm-exclusive-allocation',action='store_true');p.add_argument('--provider-evidence-json')
    p.add_argument('--mode',choices=('pilot','formal'),default='formal')
    a=p.parse_args();root=Path(a.run_root).resolve()
    with idle_lock(root):
        if a.command=='attach':value=attach(root)
        elif a.command=='finish-funding':value=finish_funding(root)
        else:
            verify_binding(root)
            if a.command=='topup':
                if not a.confirm_exclusive_allocation or any(v is None for v in (a.verified_current_balance_usd,a.total_ceiling_usd,a.reserve_usd,a.reviewer,a.balance_source)):
                    p.error('topup requires actual balance, cumulative ceiling, reserve, reviewer, evidence and exclusive allocation confirmation')
                value=topup(root,balance=a.verified_current_balance_usd,total_ceiling=a.total_ceiling_usd,reserve=a.reserve_usd,
                            reviewer=a.reviewer,evidence=a.balance_source,pilot_ceiling=a.pilot_ceiling_usd)
            elif a.command=='recover':value={'recovery_archive':str(recover_budget(root)),'paid_work_started':False}
            elif a.command=='reconcile':
                if not a.provider_evidence_json or not a.reviewer:p.error('reconcile requires provider evidence and reviewer')
                value=reconcile(root,a.provider_evidence_json,a.reviewer)
            elif a.command=='adopt-legacy-stop':value=adopt_legacy_stop(root,a.mode)
            else:
                cost,_=helpers(root);value=cost.budget_status(root)
                if (root/STOP).exists():print('额度不够',flush=True)
    print(json.dumps(value,ensure_ascii=False,allow_nan=False,indent=2))

if __name__=='__main__':main()
