"""Budget-aware serial driver for the unchanged frozen baseline2 worker.

No import, attachment, funding update or recovery command starts paid work.
Only this explicit pilot/formal command can launch a worker.
"""
import argparse
import importlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import sys
import uuid
from manage import (HERE,STOP,read,write,sha,lines,amount,now,verify_binding,helpers,
                    save_stop,credit_reason,validate_rows,tools_for,receipt_events,provider_credit,ensure_no_worker)

class ProviderCreditHalt(RuntimeError):pass

FINANCIAL_REASONS=('Measured conservative forecast exceeds available allocation',
                   'No funds for one reserved maximum-context request',
                   'Forecast exceeds CLI total-campaign ceiling',
                   'Insufficient declared funds for one maximum-context request')

def financial_fault(exc):return any(str(exc).startswith(text) for text in FINANCIAL_REASONS)

def accepted_pilot_journal(root,cases,rows):
    """Original independent audit reads accepted completed cases, not fault retries."""
    root=Path(root);path=root/'PILOT_ATTEMPTS.jsonl'
    done={(r['task_index'],r['init_index']) for r in rows}
    accepted=[{'attempt':i,'case':case,'output':str(root/'pilot'/f'case_{i:02d}'),
               'source_manifest_sha256':sha(root/'source_manifest.json'),
               'journal_kind':'VALID_COMPLETED_EPISODE_ONLY'}
              for i,case in enumerate(cases,1) if (case['task_index'],case['init_index']) in done]
    if path.exists():
        archive=root/'budget_history/pilot_journals'/str(uuid.uuid4().hex+'.jsonl')
        archive.parent.mkdir(parents=True,exist_ok=True)
        archive.write_bytes(path.read_bytes())
    tmp=path.with_suffix('.jsonl.tmp')
    with tmp.open('w',encoding='utf-8') as f:
        for row in accepted:f.write(json.dumps(row,allow_nan=False)+'\n')
        f.flush();os.fsync(f.fileno())
    tmp.replace(path)

def main():
    p=argparse.ArgumentParser();p.add_argument('--run-root',required=True)
    p.add_argument('--mode',choices=('pilot','formal'),required=True)
    p.add_argument('--max-spend-usd',required=True);p.add_argument('--resume',action='store_true')
    a=p.parse_args();root=Path(a.run_root).resolve();verify_binding(root)
    cost,common=helpers(root)
    # These original helper files remain byte-identical and source-guarded.
    original=importlib.import_module('b2_campaign');report=importlib.import_module('evaluation_report')
    from protocol import TASK_CAPS
    spec=importlib.util.spec_from_file_location('budget_owned_queue',root/'baseline2_offline_queue.py')
    queue=importlib.util.module_from_spec(spec);spec.loader.exec_module(queue)
    import fcntl
    lock=(root/'campaign.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    def stopped(signum,frame):raise KeyboardInterrupt('Operator stopped baseline2')
    signal.signal(signal.SIGTERM,stopped)
    folder=root/a.mode;folder.mkdir(exist_ok=True)
    current=None;output=None;lifecycle='STOPPED';failure=None
    try:
        ensure_no_worker(root)
        source=sha(root/'source_manifest.json')
        supplement=(root/'SUPPLEMENT_PROVENANCE.json').exists()
        if supplement:
            shared=Path(read(root/'SUPPLEMENT_PROVENANCE.json')['supplement_code_root'])
            sys.path.insert(0,str(shared))
            from table import linked_stages
            if linked_stages(root)[0]!=2:raise RuntimeError('Supplement identity is not baseline2')
        for name in ('INTERFACE_VALIDATED.json','REQUEST_CHAIN_VALIDATED.json'):original.require_marker(root,name,source)
        cfg=cost.policy(root);ceiling=amount(a.max_spend_usd)
        if not 0<ceiling<=amount(cfg['allocation_usd']):raise ValueError('CLI cumulative ceiling must fit reviewed funding allocation')
        if (root/STOP).exists():
            print('额度不够',flush=True);failure='额度不够；先核验资金并显式恢复';return 78
        for name in ('STOPPED_FOR_INFRASTRUCTURE.json','pilot/UNRESOLVED_FAULT.json','formal/UNRESOLVED_FAULT.json'):
            if (root/name).exists():raise RuntimeError('Unresolved non-budget fault; never clear it to force resume')
        pilot=a.mode=='pilot'
        if pilot:
            if ceiling>amount(cfg['pilot_ceiling_usd']):raise ValueError('Pilot ceiling exceeds its explicit cumulative allowance')
            cases=read(root/'PILOT_PREREGISTERED.json')['cases'];planned=3
        else:
            original.formal_gate(root,source);cases=original.formal_cases(read(root/'tasks.json'));planned=4000
        rows,done=validate_rows(root,a.mode,cases)
        attempts=root/'budget_history/ALL_ATTEMPTS.jsonl'
        legacy=root/'PILOT_ATTEMPTS.jsonl' if pilot else folder/'attempts.jsonl'
        prior_mode_attempts=any(record.get('mode')==a.mode for record in lines(attempts))
        if (rows or legacy.exists() or prior_mode_attempts) and not a.resume:
            raise ValueError('Existing attempts or results require explicit --resume; completed failures are retained')
        if pilot and a.resume:accepted_pilot_journal(root,cases,rows)
        samples=[] if pilot else [read(root/'pilot'/f'case_{i:02d}'/'result.json') for i in range(1,4)]
        for i,current in enumerate(cases,1):
            key=(current['task_index'],current['init_index'])
            if key in done:continue
            output=None
            verify_binding(root);queue.b1_health(root)
            billing=cost.budget_status(root)
            if billing['unpriced_requests']:raise RuntimeError('Unpriced receipt; provider reconciliation required')
            active=billing['active_request']
            if active and active.get('status')!='RECEIPT_SAVED':raise RuntimeError('In-flight request has no closed receipt')
            remaining=min(amount(billing['remaining_allocation_usd']),ceiling-amount(billing['known_spend_usd']))
            if remaining<cost.MAX_REQUEST_COST:
                save_stop(root,a.mode,'DECLARED_ALLOCATION_EXHAUSTED',current);failure='额度不够';return 78
            if not pilot:
                remaining_cases=[c for c in cases if (c['task_index'],c['init_index']) not in done]
                plan=cost.forecast(root,remaining_cases,samples+rows)
                if amount(plan['planning_cost_with_reserve_usd'])>remaining:
                    raise cost.BudgetFault('Forecast exceeds CLI total-campaign ceiling')
            output=folder/(f'case_{i:02d}' if pilot else f'task_{key[0]:03d}_init_{key[1]:02d}')
            if output.exists() or output.with_suffix('.log').exists():
                raise RuntimeError('An unrecorded prior output/log exists; audit it instead of starting a replacement')
            entry={'case':current,'mode':a.mode,'output':str(output),'source_manifest_sha256':source,'utc':now()}
            common.append(attempts,entry)
            os.environ.update(BASELINE2_ROOT=str(root),BASELINE2_EPISODE_SPEND_LIMIT_USD=str(remaining),BASELINE2_CAMPAIGN_MODE=a.mode)
            def monitor():
                verify_binding(root)
                events=receipt_events(output)
                if events and provider_credit(events[-1]):raise ProviderCreditHalt('Provider explicitly reported insufficient credit')
                live=report.generate(root,2,a.mode,'RUNNING')
                if live['integrity_issues']:raise RuntimeError('Live ledger/accounting integrity check failed')
            argv=[sys.executable,str(HERE/'worker_entry.py'),'--root',str(root),'--task-index',str(key[0]),
                  '--init-index',str(key[1]),'--output',str(output)]
            result=common.run_worker(root,output,argv,TASK_CAPS[current['family']]*110+180,on_poll=monitor)
            if result.get('status')!='VALID_EPISODE' or result.get('metric_eligible') is not True or result.get('api',{}).get('unpriced_requests'):
                reason=credit_reason(root,output,result)
                if reason:
                    save_stop(root,a.mode,reason,current,output);failure='额度不够';return 78
                write(folder/'UNRESOLVED_FAULT.json',{'case':current,'output':str(output),'result':result,
                      'metric_eligible':False,'utc':now()})
                raise RuntimeError('Non-budget infrastructure/interface/receipt fault; no automatic retry')
            if (key!=(result['task_index'],result['init_index']) or type(result['success']) is not bool
                or result.get('source_manifest_sha256')!=source or any(result['mujoco_warnings'].values())):
                raise RuntimeError('Result identity/source/success/numerical mismatch')
            common.append(folder/'episodes.jsonl',result);rows.append(result);done.add(key)
            if pilot:accepted_pilot_journal(root,cases,rows)
            summary=original.summarize(rows,planned)
            write(root/('PILOT_SUMMARY.json' if pilot else 'FORMAL_SUMMARY.json'),summary)
            report.generate(root,2,a.mode,'RUNNING');print(json.dumps(summary,ensure_ascii=False),flush=True)
        if len(done)!=planned or len(rows)!=planned:raise RuntimeError('Incomplete/duplicate coverage')
        verify_binding(root)
        final={**original.summarize(rows,planned),'status':'COMPLETE','source_manifest_sha256':source,
               'results_not_formal_metrics':pilot,'campaign_cost_including_pilot_and_faults':cost.budget_status(root),
               'budget_control_release_sha256':read(root/'BUDGET_CONTROL_BINDING.json')['release_sha256']}
        marker='PILOT_COMPLETE.json' if pilot else ('COMPLETE_OBJECT_SEMANTIC.json' if supplement else 'COMPLETE_TWO_PERTURBATIONS.json')
        write(root/marker,final)
        if not pilot:(root/'COMPLETE').write_text('4000 unique valid RM75 episodes\n',encoding='utf-8')
        lifecycle='COMPLETE'
        if supplement and not pilot:
            info=read(root/'SUPPLEMENT_PROVENANCE.json');shared=Path(info['supplement_code_root'])
            sys.path.insert(0,str(shared))
            from table import export
            export(root)
        return 0
    except BaseException as exc:
        failure=type(exc).__name__+': '+str(exc)
        if isinstance(exc,ProviderCreditHalt):
            raw=read(output/'result.json') if output and (output/'result.json').exists() else None
            if credit_reason(root,output,raw)=='PROVIDER_INSUFFICIENT_CREDIT':
                save_stop(root,a.mode,'PROVIDER_INSUFFICIENT_CREDIT',current,output);failure='额度不够';return 78
        if isinstance(exc,cost.BudgetFault) and financial_fault(exc):
            save_stop(root,a.mode,'FORECAST_OR_CEILING_INSUFFICIENT',current);failure='额度不够: '+str(exc);return 78
        if not isinstance(exc,ValueError):
            write(root/'STOPPED_FOR_INFRASTRUCTURE.json',{'status':'STOPPED','reason':failure,'case':current,
                  'output':str(output) if output else None,'metric_failure':False,'utc':now()})
        raise
    finally:
        try:report.generate(root,2,a.mode,lifecycle,error=failure)
        except Exception as exc:write(root/'REPORT_GENERATION_FAULT.json',{'error':str(exc),'original_error':failure,'metric_failure':False})
        fcntl.flock(lock,fcntl.LOCK_UN);lock.close()

if __name__=='__main__':raise SystemExit(main())
