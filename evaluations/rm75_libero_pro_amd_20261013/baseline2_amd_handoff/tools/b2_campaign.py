"""Serial CPU pilot/formal runner; no paid work at import or automatic retry."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
from handoff_common import limit_threads,read,write,sha,run_worker,append,completed_cost
from evaluation_report import generate
from cost_accounting import policy,budget_status,forecast,MAX_REQUEST_COST,amount,now,BudgetFault
limit_threads()
os.environ.update(CUDA_VISIBLE_DEVICES='',HIP_VISIBLE_DEVICES='',ROCR_VISIBLE_DEVICES='',MUJOCO_GL='osmesa',PYOPENGL_PLATFORM='osmesa',LIBGL_ALWAYS_SOFTWARE='1',GALLIUM_DRIVER='softpipe')

def summarize(rows,planned):
    valid=[r for r in rows if r.get('metric_eligible') is True and r.get('status')=='VALID_EPISODE']
    return {'planned':planned,'valid_completed':len(valid),'successes':sum(r['success'] for r in valid),
        'known_spend_usd':completed_cost(rows),'mean_complete_wall_seconds':sum(r['wall_seconds'] for r in valid)/len(valid) if valid else None,
        'mean_complete_queue_wall_seconds':sum(r.get('queue_observed_wall_seconds',r['wall_seconds']) for r in valid)/len(valid) if valid else None,
        'mean_complete_cost_usd':completed_cost(valid)/len(valid) if valid else None,
        'unpriced_requests':sum(r.get('api',{}).get('unpriced_requests',0) for r in rows)}

def formal_cases(tasks):
    return [{'task_index':tid,'init_index':init,'family':tasks[tid]['family']}
        for init in range(50) for offset in range(10) for family in range(4) for base in (0,40)
        for tid in [base+family*10+offset]]

def require_marker(root,name,source):
    value=read(root/name)
    if value.get('status')!='PASS' or value.get('source_manifest_sha256')!=source:
        raise RuntimeError('Acceptance marker missing/current source mismatch: '+name)
    return value

def formal_gate(root,source):
    if policy(root).get('pilot_only_authorization'):
        raise BudgetFault('Formal evaluation requires separately verified provider funding and owner approval')
    for name in ('INDEPENDENT_AUDIT_PASS.json','SERVO_TARGET_AUDIT_PASS.json'):
        require_marker(root,name,source)
    ready=require_marker(root,'FORMAL_READY.json',source)
    if ready.get('budget_policy_sha256')!=sha(root/'BUDGET_POLICY.json'):
        raise RuntimeError('Funding policy changed since operator review')
    if not ready.get('video_and_control_review_confirmed') or not ready.get('no_unresolved_code_bugs_confirmed'):
        raise RuntimeError('Operator must first resolve bugs and review pilot controls/video')
    completion=read(root/'PILOT_COMPLETE.json')
    if completion.get('status')!='COMPLETE' or completion.get('source_manifest_sha256')!=source:
        raise RuntimeError('Current fixed three-task pilot has not completed')
    summary=read(root/'PILOT_SUMMARY.json')
    if summary.get('valid_completed')!=3 or summary.get('unpriced_requests')!=0:
        raise RuntimeError('Three valid, fully priced pilot episodes required')
    for i in range(1,4):
        qa=read(root/'pilot'/f'case_{i:02d}'/'VIDEO_QA_PASS.json')
        if qa.get('status')!='PASS' or qa.get('gpu_used') is not False:raise RuntimeError('Missing CPU video QA')

def _stop(signum,frame):raise KeyboardInterrupt('Operator stopped the owned baseline2 campaign')

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',required=True)
    p.add_argument('--mode',choices=('pilot','formal'),required=True);p.add_argument('--max-spend-usd',type=float,required=True)
    args=p.parse_args();root=Path(args.run_root).resolve()
    if not (root/'MIGRATION_PROVENANCE.json').exists():raise RuntimeError('Prepare an owned fresh campaign first')
    sys.path.insert(0,str(root))
    from worker import verify_sources
    from protocol import TASK_CAPS
    spec=importlib.util.spec_from_file_location('owned_baseline2_queue',root/'baseline2_offline_queue.py')
    owned_queue=importlib.util.module_from_spec(spec);spec.loader.exec_module(owned_queue)
    lock=(root/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM,_stop)
    pilot=args.mode=='pilot';folder=root/('pilot' if pilot else 'formal');folder.mkdir(exist_ok=True)
    lifecycle='STOPPED';failure=None;current=None;output=None
    try:
        verify_sources(root);source=sha(root/'source_manifest.json')
        for name in ('INTERFACE_VALIDATED.json','REQUEST_CHAIN_VALIDATED.json'):require_marker(root,name,source)
        cfg=policy(root);ceiling=amount(args.max_spend_usd)
        if not 0<ceiling<=amount(cfg['allocation_usd']):raise BudgetFault('CLI ceiling must fit verified allocation')
        for marker in (root/'STOPPED_FOR_INFRASTRUCTURE.json',root/'pilot/UNRESOLVED_FAULT.json',root/'formal/UNRESOLVED_FAULT.json'):
            if marker.exists():raise RuntimeError('Saved unresolved fault; preserve and diagnose, no automatic restart')
        if pilot:
            if ceiling>amount(cfg['pilot_ceiling_usd']):raise BudgetFault('Pilot ceiling exceeds the recorded three-task allowance')
            if (root/'PILOT_ATTEMPTS.jsonl').exists():raise RuntimeError('Pilot already attempted; never rerun valid failures')
            cases=read(root/'PILOT_PREREGISTERED.json')['cases'];planned=3
            pilot_start=amount(budget_status(root)['known_spend_usd'])
        else:
            formal_gate(root,source);cases=formal_cases(read(root/'tasks.json'));planned=4000
        history=folder/'episodes.jsonl'
        rows=[json.loads(line) for line in history.read_text().splitlines()] if history.exists() else []
        done={(r['task_index'],r['init_index']) for r in rows}
        expected={(c['task_index'],c['init_index']) for c in cases}
        if len(done)!=len(rows) or not done<=expected or any(r.get('status')!='VALID_EPISODE' or r.get('metric_eligible') is not True for r in rows):
            raise RuntimeError('Prior ledger contains invalid/duplicate/out-of-scope entries')
        samples=[] if pilot else [read(root/'pilot'/f'case_{i:02d}'/'result.json') for i in range(1,4)]
        for i,current in enumerate(cases):
            key=(current['task_index'],current['init_index'])
            if key in done:continue
            verify_sources(root);owned_queue.b1_health(root)
            billing=budget_status(root)
            if billing['unpriced_requests']:raise BudgetFault('Unpriced receipt exists; reconcile before continuation')
            active=billing['active_request']
            if active and active.get('status')!='RECEIPT_SAVED':raise BudgetFault('Interrupted request lacks a closed receipt')
            spent=amount(billing['known_spend_usd'])
            remaining=min(amount(billing['remaining_allocation_usd']),ceiling-(spent-pilot_start if pilot else spent))
            if remaining<MAX_REQUEST_COST:raise BudgetFault('No funds for one reserved maximum-context request')
            if not pilot:
                remaining_cases=[c for c in cases if (c['task_index'],c['init_index']) not in done]
                plan=forecast(root,remaining_cases,samples+rows)
                if plan['planning_cost_with_reserve_usd']>float(remaining):raise BudgetFault('Forecast exceeds CLI total-campaign ceiling')
            output=folder/(f'case_{i+1:02d}' if pilot else f'task_{key[0]:03d}_init_{key[1]:02d}')
            if output.exists():raise RuntimeError('Existing unfinished output; preserve and diagnose before recovery')
            journal=root/'PILOT_ATTEMPTS.jsonl' if pilot else folder/'attempts.jsonl'
            append(journal,{'attempt':i+1,'case':current,'output':str(output),'source_manifest_sha256':source,'beijing':now()})
            os.environ.update(BASELINE2_ROOT=str(root),BASELINE2_EPISODE_SPEND_LIMIT_USD=str(remaining),BASELINE2_CAMPAIGN_MODE=args.mode)
            def monitor():
                verify_sources(root)
                report=generate(root,2,args.mode,'RUNNING')
                if report['integrity_issues']:raise RuntimeError('Live ledger/accounting integrity check failed')
            command=[sys.executable,str(root/'worker.py'),'--root',str(root),'--task-index',str(key[0]),'--init-index',str(key[1]),'--output',str(output)]
            result=run_worker(root,output,command,TASK_CAPS[current['family']]*110+180,on_poll=monitor)
            if result.get('status')!='VALID_EPISODE' or result.get('metric_eligible') is not True or result.get('api',{}).get('unpriced_requests',0):
                write(folder/'UNRESOLVED_FAULT.json',{'case':current,'output':str(output),'result':result,'metric_eligible':False,'beijing':now()})
                raise RuntimeError('Infrastructure/budget/receipt fault; excluded from score, no replacement attempt')
            if key!=(result['task_index'],result['init_index']) or type(result['success']) is not bool or any(result['mujoco_warnings'].values()):
                raise RuntimeError('Result identity, success type, or MuJoCo warning mismatch')
            append(history,result);rows.append(result);done.add(key)
            summary=summarize(rows,planned);write(root/('PILOT_SUMMARY.json' if pilot else 'FORMAL_SUMMARY.json'),summary)
            generate(root,2,args.mode,'RUNNING');print(json.dumps(summary),flush=True)
        if done!=expected or len(rows)!=planned:raise RuntimeError('Incomplete/duplicate coverage')
        verify_sources(root)
        final={**summarize(rows,planned),'status':'COMPLETE','source_manifest_sha256':source,
            'results_not_formal_metrics':pilot,'campaign_cost_including_pilot_and_faults':budget_status(root)}
        write(root/('PILOT_COMPLETE.json' if pilot else 'COMPLETE_TWO_PERTURBATIONS.json'),final)
        if not pilot:(root/'COMPLETE').write_text('4000 unique valid RM75 position/task episodes\n')
        lifecycle='COMPLETE';return 0
    except BaseException as exc:
        failure=type(exc).__name__+': '+str(exc)
        if isinstance(exc,BudgetFault):
            write(root/'BUDGET_LIMIT.json',{'status':'BUDGET_OR_TIME_STOP','reason':failure,'metric_failure':False,'case':current,'beijing':now()})
        else:
            write(root/'STOPPED_FOR_INFRASTRUCTURE.json',{'status':'STOPPED','reason':failure,'case':current,
                'output':str(output) if output else None,'metric_failure':False,'beijing':now()})
        raise
    finally:
        try:generate(root,2,args.mode,lifecycle,error=failure)
        except Exception as exc:write(root/'REPORT_GENERATION_FAULT.json',{'error':str(exc),'original_error':failure,'metric_failure':False})
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()

if __name__=='__main__':raise SystemExit(main())
